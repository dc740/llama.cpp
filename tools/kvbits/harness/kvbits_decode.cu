// kvbits_decode.cu — Pascal (sm_61) two-pass coded-attention decode kernels.
//
// Implements the DECODE-SPEC.md two-pass decode (tools/kvbits/DECODE-SPEC.md):
//   pass 1: fold q through W_K, score it against the int4 codes (plus the
//           key-offset fold and the RoPE-mean correction), merge with the
//           exact sink+window scores, online softmax in exp2 space;
//   pass 2: average the codes under the softmax weights, apply W_V, add the
//           value-offset fold weighted by the coded mass, add the exact part.
//
// Paper section 2.3 kernel, ported to sm_61 constraints (no fp16 ALU, no
// cp.async): nibble unpack in fp32 (2*x-15), [even|odd] z_ord ordering,
// branchless ring wrap col = colraw - 1[colraw >= stride]*(stride - g2),
// coalesced 32-byte byte tiles (one warp per 32 tokens), exp2-space online
// softmax. Correctness-first: all math in fp32, no DP4A path yet.
//
// The kernel is validated against kvbits_ref.cpp (linked in) on the frozen
// captures; `bench` mode compares it with exact attention (cublas SGEMM +
// softmax + PV) on synthetic data at 8k-32k tokens.
//
// Build: nvcc -O3 -arch=sm_61 -std=c++14 kvbits_decode.cu kvbits_ref.cpp \
//            -lcublas -o kvbits_decode
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "kvbits_ref.h"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "cuda %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

// ---- geometry caps (both target artifacts fit) ----
#define MAX_R    1536   // r_layer cap (qwen codec 1536, muse 384)
#define MAX_HALF 768    // r_layer/2 cap
#define MAX_D    256    // head dim cap
#define MAX_NE   512    // exact tokens cap
#define NT       256    // threads per block

// ===================================================================
// pass 1 — per-head block. Fold qh, exact scores, coded scores in
// 32-token tiles (warp per token), online max/sum in exp2 space.
// ===================================================================
__global__ void kvbits_pass1(
        const float* __restrict__ q,        // [H_q, d]
        const uint8_t* __restrict__ zp,     // [n, stride] packed codes
        const float* __restrict__ kx,       // [H_kv, n_e, d] exact keys
        const float* __restrict__ rope_m,   // [n, H_kv, d] or null (NoPE)
        const float* __restrict__ WK,       // [H_kv, d, r_layer] even|odd order
        const float* __restrict__ sK,       // [H_kv]
        const float* __restrict__ cK_f,     // [H_kv, d]
        const float* __restrict__ mu,       // [H_kv, d]
        float* __restrict__ s_all,          // [H_q, n + n_e] scores (log2)
        float* __restrict__ m_out,          // [H_q] log2 max
        float* __restrict__ sum_out,        // [H_q] sum 2^(s - m)
        int d, int r_layer, int half, int g,
        int n, int n_e, int stride, int g2, int s2, float scale)
{
    const int h = blockIdx.x, kvh = h / g;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float qs[MAX_D];
    __shared__ float qh[MAX_R];
    __shared__ unsigned short idxs[MAX_HALF];
    __shared__ float red[NT];
    __shared__ float ckrm;

    // layer byte-slice index table: b in [0,half) -> row byte offset,
    // global [0:g2) + band [s2:s2+..) with branchless ring wrap
    for (int b = tid; b < half; b += NT) {
        int raw = s2 + (b - g2);
        int wrap = (raw >= stride) ? (stride - g2) : 0;
        idxs[b] = (unsigned short)((b < g2) ? b : raw - wrap);
    }
    for (int i = tid; i < d; i += NT) qs[i] = q[(size_t)h * d + i];
    __syncthreads();

    // fold: qh[h,r] = sum_i q[h,i] * sK * WK[kvh,i,r]
    {
        const float sk = sK[kvh];
        const float* wk = WK + (size_t)kvh * d * r_layer;
        for (int r = tid; r < r_layer; r += NT) {
            float acc = 0.f;
            for (int i = 0; i < d; i++) acc += qs[i] * sk * wk[(size_t)i * r_layer + r];
            qh[r] = acc;
        }
    }
    // key-offset fold + NoPE constant RoPE term (rope_m == null -> R_p mu == mu)
    {
        const float* ckf = cK_f + (size_t)kvh * d;
        const float* mup = mu + (size_t)kvh * d;
        float ckpart = 0.f;
        for (int i = tid; i < d; i += NT)
            ckpart += qs[i] * (ckf[i] + (rope_m ? 0.f : scale * mup[i]));
        red[tid] = ckpart;
        __syncthreads();
        for (int off = NT / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        if (tid == 0) ckrm = red[0];
        __syncthreads();
    }

    // online max/sum seeded with the exact stream, then coded tiles
    float m_thr = -INFINITY, sum_thr = 0.f;
    for (int te = tid; te < n_e; te += NT) {
        const float* kr = kx + ((size_t)kvh * n_e + te) * d;
        float acc = 0.f;
        for (int i = 0; i < d; i++) acc += qs[i] * scale * kr[i];
        s_all[(size_t)h * (n + n_e) + n + te] = acc;
        if (acc > m_thr) { sum_thr = sum_thr * exp2f(m_thr - acc) + 1.f; m_thr = acc; }
        else sum_thr += exp2f(acc - m_thr);
    }
    __syncthreads();

    const int nchunk = half / 32;
    const int H_kv = gridDim.x / g;
    for (int t0 = 0; t0 < n; t0 += 32) {
        // 8 warps x 4 tokens per tile: t = t0 + warp + 8*j
        float sacc[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) sacc[j] = 0.f;
        #pragma unroll 8
        for (int c = 0; c < nchunk; c++) {
            const int b = c * 32 + lane;
            const int bi = idxs[b];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int t = t0 + warp + 8 * j;
                const uint8_t byte = (t < n) ? zp[(size_t)t * stride + bi] : 0;
                sacc[j] += qh[b] * ((float)(byte & 15) * 2.f - 15.f)        // evens
                         + qh[half + b] * ((float)(byte >> 4) * 2.f - 15.f); // odds
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int t = t0 + warp + 8 * j;
            float s = sacc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0 && t < n) {
                if (rope_m) {
                    const float* rp = rope_m + ((size_t)t * H_kv + kvh) * d;
                    float rm = 0.f;
                    for (int i = 0; i < d; i++) rm += qs[i] * scale * rp[i];
                    s += rm;
                }
                s += ckrm;
                s_all[(size_t)h * (n + n_e) + t] = s;
                if (s > m_thr) { sum_thr = sum_thr * exp2f(m_thr - s) + 1.f; m_thr = s; }
                else sum_thr += exp2f(s - m_thr);
            }
        }
    }

    // block reduce -> final log2 max and denominator
    red[tid] = m_thr;
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    const float mf = red[0];
    red[tid] = sum_thr * exp2f(m_thr - mf);
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid == 0) { m_out[h] = mf; sum_out[h] = red[0]; }
}

// ===================================================================
// pass 2 — per-head block. u[r] = sum_t p_c(t) z_ord[t,r] under the
// softmax weights (codes re-read once), folded through W_V, plus the
// value-offset fold and the exact sink+window part.
// ===================================================================
__global__ void kvbits_pass2(
        const uint8_t* __restrict__ zp,     // [n, stride]
        const float* __restrict__ s_all,    // [H_q, n + n_e]
        const float* __restrict__ m_out,    // [H_q]
        const float* __restrict__ sum_out,  // [H_q]
        const float* __restrict__ vx,       // [H_kv, n_e, d]
        const float* __restrict__ WV,       // [H_kv, r_layer, d] even|odd order
        const float* __restrict__ sV,       // [H_kv]
        const float* __restrict__ cV_f,     // [H_kv, d]
        float* __restrict__ out,            // [H_q, d]
        int d, int r_layer, int half, int g,
        int n, int n_e, int stride, int g2, int s2)
{
    const int h = blockIdx.x, kvh = h / g;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ unsigned short idxs[MAX_HALF];
    __shared__ float pex[MAX_NE];
    __shared__ float red[NT];
    __shared__ float cmass_s;

    for (int b = tid; b < half; b += NT) {
        int raw = s2 + (b - g2);
        int wrap = (raw >= stride) ? (stride - g2) : 0;
        idxs[b] = (unsigned short)((b < g2) ? b : raw - wrap);
    }
    const float m = m_out[h];
    const float inv = 1.f / sum_out[h];
    for (int te = tid; te < n_e; te += NT)
        pex[te] = exp2f(s_all[(size_t)h * (n + n_e) + n + te] - m) * inv;
    __syncthreads();

    // warp w owns tokens t = w + 8*j, w+32, ... ; thread accumulates u for
    // r = c*32 + lane (evens) and half + c*32 + lane (odds)
    const int nchunk = half / 32;
    float ue[MAX_HALF / 32], uo[MAX_HALF / 32];
    #pragma unroll
    for (int c = 0; c < MAX_HALF / 32; c++) { ue[c] = 0.f; uo[c] = 0.f; }
    float cm = 0.f;
    for (int t0 = 0; t0 < n; t0 += 32) {
        // 8 warps x 4 tokens per tile: t = t0 + warp + 8*j. t is warp-uniform,
        // so v is already identical on every lane - no broadcast needed.
        float p[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int t = t0 + warp + 8 * j;
            float v = 0.f;
            if (t < n) {
                const float s = s_all[(size_t)h * (n + n_e) + t];
                v = exp2f(s - m) * inv;
            }
            p[j] = v;
            if (lane == 0) cm += v;
        }
        #pragma unroll
        for (int c = 0; c < MAX_HALF / 32; c++) {
            if (c >= nchunk) break;
            const int b = c * 32 + lane;
            const int bi = idxs[b];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int t = t0 + warp + 8 * j;
                const uint8_t byte = (t < n) ? zp[(size_t)t * stride + bi] : 0;
                ue[c] += p[j] * ((float)(byte & 15) * 2.f - 15.f);
                uo[c] += p[j] * ((float)(byte >> 4) * 2.f - 15.f);
            }
        }
    }

    // coded mass
    red[tid] = cm;
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid == 0) cmass_s = red[0];
    __syncthreads();

    // ---- reduce the u partials across the 8 warps (warp w owns t = w mod 8).
    // Every warp covers the full r range, so the reduce is serialized against
    // warp 0's accumulator via the shared buffer. c-loops stay fully unrolled
    // so ue/uo stay in registers (dynamic c would spill them to local memory).
    __shared__ float usbuf[MAX_R];
    __shared__ float us[MAX_R];
    for (int w = 1; w < 8; w++) {
        if (warp == w) {
            #pragma unroll
            for (int c = 0; c < MAX_HALF / 32; c++) {
                if (c < nchunk) {
                    usbuf[c * 32 + lane] = ue[c];
                    usbuf[half + c * 32 + lane] = uo[c];
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int c = 0; c < MAX_HALF / 32; c++) {
                if (c < nchunk) {
                    ue[c] += usbuf[c * 32 + lane];
                    uo[c] += usbuf[half + c * 32 + lane];
                }
            }
        }
        __syncthreads();
    }
    if (warp == 0) {
        #pragma unroll
        for (int c = 0; c < MAX_HALF / 32; c++) {
            if (c < nchunk) {
                us[c * 32 + lane] = ue[c];
                us[half + c * 32 + lane] = uo[c];
            }
        }
    }
    __syncthreads();

    // ---- fold u through W_V: thread (i, r-half), coalesced over i ----
    const float* wv = WV + (size_t)kvh * r_layer * d;
    const int k2 = tid / d;      // 2-way r split (d == 128, NT == 256)
    const int i = tid % d;
    float acc = 0.f;
    #pragma unroll 8
    for (int r = k2; r < r_layer; r += 2)
        acc += us[r] * wv[(size_t)r * d + i];
    red[tid] = acc;
    __syncthreads();
    if (tid < d) {
        float oc = (red[tid] + red[tid + d]) * sV[kvh] + cmass_s * cV_f[kvh * d + tid];
        const float* vr = vx + (size_t)kvh * n_e * d;
        float oe = 0.f;
        for (int te = 0; te < n_e; te++) oe += pex[te] * vr[(size_t)te * d + tid];
        out[h * d + tid] = oc + oe;
    }
}

// ---- host wrapper: one decode step, two launches ----
struct DecodeBufs {
    float *dq, *dkx_e, *dvx_e, *drope, *dWK, *dWV, *dsK, *dsV, *dcK, *dcV, *dmu;
    float *ds_all, *dm, *dsum, *dout;
    uint8_t *dzp;
};
static void decode_launch(const DecodeParams& p, const DecodeBufs& b, float scale,
                          cudaStream_t stream = 0) {
    kvbits_pass1<<<p.H_q, NT, 0, stream>>>(
        b.dq, b.dzp, b.dkx_e, b.drope, b.dWK, b.dsK, b.dcK, b.dmu,
        b.ds_all, b.dm, b.dsum, p.d, p.r_layer, p.r_layer / 2, p.H_q / p.H_kv,
        p.n_coded, p.n_exact, p.stride, p.g2, p.s2, scale);
    kvbits_pass2<<<p.H_q, NT, 0, stream>>>(
        b.dzp, b.ds_all, b.dm, b.dsum, b.dvx_e, b.dWV, b.dsV, b.dcV, b.dout,
        p.d, p.r_layer, p.r_layer / 2, p.H_q / p.H_kv,
        p.n_coded, p.n_exact, p.stride, p.g2, p.s2);
}

// ===================================================================
// exact-attention baseline for the bench: GQA cublas SGEMM scores +
// transpose + softmax + PV. kx/vx are [H_kv, n, d].
// ===================================================================
__global__ void k_transpose(const float* __restrict__ s_t, float* __restrict__ s,
                            int H_q, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)H_q * n) return;
    const int h = idx % H_q, t = idx / H_q;
    s[(size_t)h * n + t] = s_t[idx];
}
__global__ void k_softmax_row(float* s, int n) {
    __shared__ float red[NT];
    __shared__ float mx, sum;
    const int tid = threadIdx.x;
    float* row = s + (size_t)blockIdx.x * n;
    float m = -INFINITY;
    for (int i = tid; i < n; i += NT) m = fmaxf(m, row[i]);
    red[tid] = m;
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float sm = 0.f;
    for (int i = tid; i < n; i += NT) sm += exp2f(row[i] - mx);
    red[tid] = sm;
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    sum = red[0];
    __syncthreads();
    for (int i = tid; i < n; i += NT) row[i] = exp2f(row[i] - mx) / sum;
}
__global__ void k_ex_pv(const float* __restrict__ s_all, const float* __restrict__ vx,
                        float* __restrict__ out, int H_q, int H_kv, int d, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_q * d) return;
    const int h = idx / d, i = idx % d;
    const int kvh = h / (H_q / H_kv);
    const float* vr = vx + (size_t)kvh * n * d;
    const float* pr = s_all + (size_t)h * n;
    float a = 0.f;
    for (int t = 0; t < n; t++) a += pr[t] * vr[(size_t)t * d + i];
    out[idx] = a;
}

static void exact_launch(cublasHandle_t cb, const float* q, const float* kx,
                         const float* vx, float* s_t, float* s_all, float* out,
                         int H_q, int H_kv, int d, int n, float scale,
                         cudaStream_t stream) {
    const float zero = 0.f;
    const int g = H_q / H_kv;
    cublasSetStream(cb, stream);
    // per-kvh-head score GEMM: C'[g, n] col-major (ldc H_q) lands in
    // s_t[t*H_q + kvh*g + hh], i.e. s_t is [n, H_q]
    for (int kvh = 0; kvh < H_kv; kvh++)
        cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, g, n, d, &scale,
                    q + (size_t)kvh * g * d, d, kx + (size_t)kvh * n * d, d,
                    &zero, s_t + kvh * g, H_q);
    k_transpose<<<(H_q * n + NT - 1) / NT, NT, 0, stream>>>(s_t, s_all, H_q, n);
    k_softmax_row<<<H_q, NT, 0, stream>>>(s_all, n);
    k_ex_pv<<<(H_q * d + NT - 1) / NT, NT, 0, stream>>>(s_all, vx, out, H_q, H_kv, d, n);
}

// ===================================================================
// manifest / capture loading (frozen-artifact contract, see harness.cpp)
// ===================================================================
struct Tensor {
    std::vector<float> f; std::vector<uint8_t> u8;
    bool is_u8 = false; std::vector<int> shape;
};
static bool load_bin(const std::string& path, const std::string& shapestr,
                     const std::string& dtype, Tensor& t) {
    int64_t count = 1;
    std::stringstream ss(shapestr); std::string dim;
    while (std::getline(ss, dim, '_')) { t.shape.push_back(atoi(dim.c_str())); count *= t.shape.back(); }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path.c_str()); return false; }
    t.is_u8 = dtype == "uint8"; size_t got;
    if (t.is_u8) { t.u8.resize(count); got = fread(t.u8.data(), 1, count, f); }
    else { t.f.resize(count); got = fread(t.f.data(), 4, count, f); }
    fclose(f);
    return got == (size_t)count;
}

struct Manifest {
    int H_q = 0, H_kv = 0, d = 0, r_layer = 0;
    struct LConst { int g2, s2; std::map<std::string, Tensor> t; };
    std::map<int, LConst> layers;
    struct Cap { std::string tag; int layer; std::map<std::string, Tensor> t; };
    std::vector<Cap> caps;
};
static bool load_manifest(const std::string& dir, Manifest& M) {
    std::ifstream in(dir + "/manifest.flat");
    if (!in) { fprintf(stderr, "no manifest.flat in %s\n", dir.c_str()); return false; }
    std::string line;
    while (std::getline(in, line)) {
        std::stringstream ls(line);
        std::string kind; ls >> kind;
        if (kind == "codec") { double th; ls >> M.H_q >> M.H_kv >> M.d >> M.r_layer >> th; }
        else if (kind == "layer") { int li, g2, s2; ls >> li >> g2 >> s2; M.layers[li].g2 = g2; M.layers[li].s2 = s2; }
        else if (kind == "cten") {
            int li; std::string nm, fl, sh, dt; ls >> li >> nm >> fl >> sh >> dt;
            if (!load_bin(dir + "/" + fl, sh, dt, M.layers[li].t[nm])) return false;
        } else if (kind == "cap") { Manifest::Cap c; int nn; ls >> c.tag >> c.layer >> nn; M.caps.push_back(c); }
        else if (kind == "ten") {
            std::string tag, tk, fl, sh, dt; ls >> tag >> tk >> fl >> sh >> dt;
            for (auto& c : M.caps) if (c.tag == tag) load_bin(dir + "/" + fl, sh, dt, c.t[tk]);
        }
    }
    return true;
}

static float* dcopy(const float* h, size_t n) {
    float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemcpy(p, h, n * 4, cudaMemcpyHostToDevice));
    return p;
}
static uint8_t* dcopy8(const uint8_t* h, size_t n) {
    uint8_t* p; CK(cudaMalloc(&p, n)); CK(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice));
    return p;
}

// ===================================================================
// validation mode: kernel vs kvbits_ref.cpp on every capture
// ===================================================================
static int run_validation(const std::string& dir) {
    Manifest M;
    if (!load_manifest(dir, M)) return 1;
    printf("kvbits_decode: H_q=%d H_kv=%d d=%d r_layer=%d caps=%zu\n",
           M.H_q, M.H_kv, M.d, M.r_layer, M.caps.size());
    const float scale = 1.4426950408889634f / sqrtf((float)M.d);
    int npass = 0, ncap = 0;
    double worst_rel = 0, worst_abs = 0;
    for (auto& c : M.caps) {
        Manifest::LConst& lc = M.layers[c.layer];
        Tensor &q = c.t["q"], &zp = c.t["zp"], &kx = c.t["kx"], &vx = c.t["vx"],
               &rope_m = c.t["rope_m"], &ref = c.t["out_ref"];
        const int n = zp.shape[0], stride = zp.shape[1], n_e = kx.shape[1];
        DecodeParams p{M.H_q, M.H_kv, M.d, M.r_layer, n, n_e, stride,
                       lc.g2, lc.s2,
                       lc.t["WK"].f.data(), lc.t["WV"].f.data(), lc.t["sK"].f.data(),
                       lc.t["sV"].f.data(), lc.t["cK_f"].f.data(), lc.t["cV_f"].f.data(),
                       lc.t["mu"].f.data()};
        DecodeBufs b{};
        b.dq = dcopy(q.f.data(), q.f.size());
        b.dzp = dcopy8(zp.u8.data(), zp.u8.size());
        b.dkx_e = dcopy(kx.f.data(), kx.f.size());
        b.dvx_e = dcopy(vx.f.data(), vx.f.size());
        b.drope = dcopy(rope_m.f.data(), rope_m.f.size());
        b.dWK = dcopy(lc.t["WK"].f.data(), lc.t["WK"].f.size());
        b.dWV = dcopy(lc.t["WV"].f.data(), lc.t["WV"].f.size());
        b.dsK = dcopy(lc.t["sK"].f.data(), lc.t["sK"].f.size());
        b.dsV = dcopy(lc.t["sV"].f.data(), lc.t["sV"].f.size());
        b.dcK = dcopy(lc.t["cK_f"].f.data(), lc.t["cK_f"].f.size());
        b.dcV = dcopy(lc.t["cV_f"].f.data(), lc.t["cV_f"].f.size());
        b.dmu = dcopy(lc.t["mu"].f.data(), lc.t["mu"].f.size());
        CK(cudaMalloc(&b.ds_all, (size_t)M.H_q * (n + n_e) * 4));
        CK(cudaMalloc(&b.dm, M.H_q * 4));
        CK(cudaMalloc(&b.dsum, M.H_q * 4));
        CK(cudaMalloc(&b.dout, (size_t)M.H_q * M.d * 4));

        decode_launch(p, b, scale);
        CK(cudaDeviceSynchronize());

        std::vector<float> out(M.H_q * M.d), ref_out(M.H_q * M.d);
        CK(cudaMemcpy(out.data(), b.dout, M.H_q * M.d * 4, cudaMemcpyDeviceToHost));
        kvbits_decode_ref(p, q.f.data(), zp.u8.data(), kx.f.data(), vx.f.data(),
                          rope_m.f.data(), ref_out.data());

        double maxabs = 0, maxrel = 0, maxrel_mag = 0, dot = 0, na = 0, nb = 0, refrel = 0;
        for (int i = 0; i < M.H_q * M.d; i++) {
            const double df = fabs((double)out[i] - ref_out[i]);
            const double rl = df / (fabs((double)ref_out[i]) + 1e-6);
            maxabs = df > maxabs ? df : maxabs;
            maxrel = rl > maxrel ? rl : maxrel;
            if (fabs((double)ref_out[i]) >= 1e-2) maxrel_mag = rl > maxrel_mag ? rl : maxrel_mag;
            dot += (double)out[i] * ref_out[i];
            na += (double)out[i] * out[i]; nb += (double)ref_out[i] * ref_out[i];
            const double rf = fabs((double)ref_out[i] - ref.f[i]) / (fabs((double)ref.f[i]) + 1e-6);
            refrel = rf > refrel ? rf : refrel;
        }
        const double cos = dot / (sqrt(na) * sqrt(nb) + 1e-12);
        const bool pass = maxabs < 1e-3;   // harness gate (same as harness.cpp)
        ncap++; npass += pass;
        worst_rel = maxrel > worst_rel ? maxrel : worst_rel;
        worst_abs = maxabs > worst_abs ? maxabs : worst_abs;
        printf("%-28s maxabs=%.3e maxrel=%.3e maxrel(|r|>=1e-2)=%.3e cos=%.8f refrel=%.3e %s\n",
               c.tag.c_str(), maxabs, maxrel, maxrel_mag, cos, refrel, pass ? "PASS" : "FAIL");
        cudaFree(b.dq); cudaFree(b.dzp); cudaFree(b.dkx_e); cudaFree(b.dvx_e); cudaFree(b.drope);
        cudaFree(b.dWK); cudaFree(b.dWV); cudaFree(b.dsK); cudaFree(b.dsV);
        cudaFree(b.dcK); cudaFree(b.dcV); cudaFree(b.dmu);
        cudaFree(b.ds_all); cudaFree(b.dm); cudaFree(b.dsum); cudaFree(b.dout);
    }
    printf("KVBITS-%s worst_rel=%.3e worst_abs=%.3e %d/%d pass\n",
           npass == ncap && ncap ? "OK" : "FAIL", worst_rel, worst_abs, npass, ncap);
    return npass == ncap && ncap ? 0 : 1;
}

// ===================================================================
// bench mode: synthetic data, coded (2 launches) vs exact (cublas), per
// layer, single stream. Geometries: qwen-captures (H_kv=8, r_layer=1536,
// RoPE) and muse (H_kv=2, r_layer=384, NoPE). A small correctness check
// vs kvbits_ref runs first per geometry (the muse geometry exercises the
// non-64-aligned g2=32 band).
// ===================================================================
static uint32_t rng_state = 12345;
static float frand() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return (float)((rng_state >> 8) & 0xffffff) / (float)0x1000000 * 2.f - 1.f;
}

static int bench_geometry(const char* name, int H_q, int H_kv, int d, int r_layer,
                          int stride, int g2, int s2, bool rope, int n_test,
                          int n_check, cublasHandle_t cb) {
    const int n_e = 132;
    const float scale = 1.4426950408889634f / sqrtf((float)d);
    printf("geometry %s: H_q=%d H_kv=%d d=%d r_layer=%d stride=%d g2=%d s2=%d rope=%d\n",
           name, H_q, H_kv, d, r_layer, stride, g2, s2, rope);

    // synthetic inputs
    std::vector<float> q(H_q * d);
    std::vector<float> kx_e((size_t)H_kv * n_e * d), vx_e((size_t)H_kv * n_e * d);
    std::vector<float> kx_full((size_t)H_kv * n_test * d), vx_full((size_t)H_kv * n_test * d);
    std::vector<uint8_t> zp((size_t)n_test * stride);
    std::vector<float> WK((size_t)H_kv * d * r_layer), WV((size_t)H_kv * r_layer * d);
    std::vector<float> sK(H_kv, 1.f), sV(H_kv, 1.f), cK_f(H_kv * d), cV_f(H_kv * d),
                       mu(H_kv * d), rope_m;
    if (rope) rope_m.resize((size_t)n_test * H_kv * d);
    for (auto& x : q) x = frand();
    for (auto& x : kx_full) x = frand();
    for (auto& x : vx_full) x = frand();
    std::memcpy(kx_e.data(), kx_full.data(), kx_e.size() * 4);
    std::memcpy(vx_e.data(), vx_full.data(), vx_e.size() * 4);
    for (auto& x : zp) x = (uint8_t)(rng_state >> 8);
    for (auto& x : WK) x = frand() * 0.1f;
    for (auto& x : WV) x = frand() * 0.1f;
    for (auto& x : cK_f) x = frand() * 0.02f;
    for (auto& x : cV_f) x = frand() * 0.02f;
    for (auto& x : mu) x = frand() * 0.02f;
    for (auto& x : rope_m) x = frand() * 0.02f;

    DecodeBufs b{};
    b.dq = dcopy(q.data(), q.size());
    b.dzp = dcopy8(zp.data(), zp.size());
    b.dkx_e = dcopy(kx_e.data(), kx_e.size());
    b.dvx_e = dcopy(vx_e.data(), vx_e.size());
    b.drope = rope ? dcopy(rope_m.data(), rope_m.size()) : nullptr;
    b.dWK = dcopy(WK.data(), WK.size());
    b.dWV = dcopy(WV.data(), WV.size());
    b.dsK = dcopy(sK.data(), sK.size());
    b.dsV = dcopy(sV.data(), sV.size());
    b.dcK = dcopy(cK_f.data(), cK_f.size());
    b.dcV = dcopy(cV_f.data(), cV_f.size());
    b.dmu = dcopy(mu.data(), mu.size());
    CK(cudaMalloc(&b.ds_all, (size_t)H_q * (n_test + n_e) * 4));
    CK(cudaMalloc(&b.dm, H_q * 4));
    CK(cudaMalloc(&b.dsum, H_q * 4));
    CK(cudaMalloc(&b.dout, (size_t)H_q * d * 4));
    float *dkx_f = dcopy(kx_full.data(), kx_full.size());
    float *dvx_f = dcopy(vx_full.data(), vx_full.size());
    float *ds_t = nullptr, *ds_ex = nullptr;
    CK(cudaMalloc(&ds_t, (size_t)n_test * H_q * 4));
    CK(cudaMalloc(&ds_ex, (size_t)H_q * n_test * 4));

    // small correctness check vs kvbits_ref (coded region only, n_check tokens)
    {
        DecodeParams p{H_q, H_kv, d, r_layer, n_check, n_e, stride, g2, s2,
                       WK.data(), WV.data(), sK.data(), sV.data(), cK_f.data(),
                       cV_f.data(), mu.data()};
        decode_launch(p, b, scale);
        CK(cudaDeviceSynchronize());
        std::vector<float> out(H_q * d), ref_out(H_q * d);
        CK(cudaMemcpy(out.data(), b.dout, H_q * d * 4, cudaMemcpyDeviceToHost));
        // kvbits_ref has no NoPE mode: for rope==false feed it the constant
        // mu-rows (R_p mu == mu), which its per-token term reduces to.
        std::vector<float> rope_const;
        const float* rope_ref = rope ? rope_m.data() : nullptr;
        if (!rope) {
            rope_const.resize((size_t)n_check * H_kv * d);
            for (int t = 0; t < n_check; t++)
                for (int kvh = 0; kvh < H_kv; kvh++)
                    std::memcpy(rope_const.data() + ((size_t)t * H_kv + kvh) * d,
                                mu.data() + (size_t)kvh * d, d * 4);
            rope_ref = rope_const.data();
        }
        kvbits_decode_ref(p, q.data(), zp.data(), kx_e.data(), vx_e.data(),
                          rope_ref, ref_out.data());
        // magnitude-aware maxrel, same metric as the capture validation:
        // synthetic random codes produce wide score distributions and many
        // near-zero outputs where fp32 noise dominates plain maxrel.
        double maxrel = 0;
        for (int i = 0; i < H_q * d; i++) {
            if (fabs((double)ref_out[i]) < 1e-2) continue;
            const double rl = fabs((double)out[i] - ref_out[i]) / (fabs((double)ref_out[i]) + 1e-6);
            maxrel = rl > maxrel ? rl : maxrel;
        }
        printf("  check n=%d: kernel vs kvbits_ref maxrel=%.3e %s\n",
               n_check, maxrel, maxrel < 1e-3 ? "PASS" : "FAIL");
        if (maxrel >= 1e-3) return 1;
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    printf("%-8s %-14s %-14s %-8s\n", "n", "coded ms", "exact ms", "ratio");
    for (int n : {8192, 16384, 32768}) {
        DecodeParams p{H_q, H_kv, d, r_layer, n, n_e, stride, g2, s2,
                       WK.data(), WV.data(), sK.data(), sV.data(), cK_f.data(),
                       cV_f.data(), mu.data()};
        auto coded_run = [&]() { decode_launch(p, b, scale); };
        auto exact_run = [&]() {
            exact_launch(cb, b.dq, dkx_f, dvx_f, ds_t, ds_ex, b.dout,
                         H_q, H_kv, d, n, scale, 0);
        };
        for (int i = 0; i < 3; i++) { coded_run(); exact_run(); }
        CK(cudaDeviceSynchronize());
        float ms;
        const int iters = 20;
        cudaEventRecord(ev0); for (int i = 0; i < iters; i++) coded_run(); cudaEventRecord(ev1);
        CK(cudaDeviceSynchronize()); cudaEventElapsedTime(&ms, ev0, ev1);
        const float coded_ms = ms / iters;
        cudaEventRecord(ev0); for (int i = 0; i < iters; i++) exact_run(); cudaEventRecord(ev1);
        CK(cudaDeviceSynchronize()); cudaEventElapsedTime(&ms, ev0, ev1);
        const float exact_ms = ms / iters;
        printf("%-8d %-14.3f %-14.3f %-8.2f\n", n, coded_ms, exact_ms, coded_ms / exact_ms);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(b.dq); cudaFree(b.dzp); cudaFree(b.dkx_e); cudaFree(b.dvx_e); cudaFree(b.drope);
    cudaFree(b.dWK); cudaFree(b.dWV); cudaFree(b.dsK); cudaFree(b.dsV);
    cudaFree(b.dcK); cudaFree(b.dcV); cudaFree(b.dmu);
    cudaFree(b.ds_all); cudaFree(b.dm); cudaFree(b.dsum); cudaFree(b.dout);
    cudaFree(dkx_f); cudaFree(dvx_f); cudaFree(ds_t); cudaFree(ds_ex);
    return 0;
}

static int run_bench() {
    cublasHandle_t cb; cublasCreate(&cb);
    int rc = 0;
    // qwen-captures geometry (captures: H_q=32 H_kv=8 d=128 r_layer=1536 r=4096)
    rc |= bench_geometry("qwen", 32, 8, 128, 1536, 2048, 128, 128, true, 32768, 1024, cb);
    // muse artifact geometry (SERVING-INTEGRATION.md: NoPE, r=512)
    rc |= bench_geometry("muse", 32, 2, 128, 384, 256, 32, 32, false, 32768, 1024, cb);
    cublasDestroy(cb);
    return rc;
}

int main(int argc, char** argv) {
    setbuf(stdout, NULL);
    if (argc < 2) { fprintf(stderr, "usage: kvbits_decode CAPTUREDIR | kvbits_decode bench\n"); return 2; }
    std::string mode = argv[1];
    if (mode == "bench") return run_bench();
    return run_validation(mode);
}