// proto_cuda.cu — CUDA Pascal prototype of the kvbits decode step.
// v1: correctness-first naive fp32 — validates numerics against frozen captures,
// then benchmarks. Optimization iterations follow with harness as regression proof.
// Build: nvcc -O3 -arch=sm_61 proto_cuda.cu -o proto_cuda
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

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "cuda %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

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

// ---- device kernels ----
// per-block layer-slice extraction: block per token t, threads copy bytes
__global__ void k_slice(const uint8_t* zp, uint8_t* zsl, int n, int stride, int g2, int s2, int b2) {
    int t = blockIdx.x;
    if (t >= n) return;
    const uint8_t* row = zp + (size_t)t * stride;
    uint8_t* dst = zsl + (size_t)t * (g2 + b2);
    for (int i = threadIdx.x; i < g2 + b2; i += blockDim.x) {
        if (i < g2) dst[i] = row[i];
        else {
            int j = i - g2;
            int src = (s2 + j < stride) ? s2 + j : g2 + (j - (stride - s2));
            dst[i] = row[src];
        }
    }
}

// unpack: thread per byte -> two fp32 in z_ord [n, r_layer], evens | odds layout
__global__ void k_unpack(const uint8_t* zsl, float* z_ord, int n, int r_layer) {
    int half = r_layer / 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)n * half) return;
    int t = idx / half, i = idx % half;
    uint8_t b = zsl[idx];
    z_ord[(size_t)t * r_layer + i] = (float)((b & 15) * 2 - 15);
    z_ord[(size_t)t * r_layer + half + i] = (float)((b >> 4) * 2 - 15);
}

// fold queries: thread per (h, r): qh[h,r] = sum_i q[h,i]*sK*WK[hk,i,r]
__global__ void k_qfold(const float* q, const float* WK, const float* sK,
                        float* qh, int H_q, int g, int d, int r_layer) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_q * r_layer) return;
    int h = idx / r_layer, r = idx % r_layer;
    int hk = h / g;
    float sk = sK[hk];
    const float* wk = WK + (size_t)hk * d * r_layer;
    float acc = 0.f;
    for (int i = 0; i < d; i++) acc += q[h * d + i] * sk * wk[(size_t)i * r_layer + r];
    qh[idx] = acc;
}

// scores pass: thread per (h, t): s = qh[h].z_ord[t] + ck + rope + separate exact pass
__global__ void k_scores(const float* qh, const float* z_ord, const float* q,
                         const float* cK_f, const float* rope_m, const float* kx,
                         float* s_all, int H_q, int g, int d, int r_layer,
                         int n, int n_e, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_q * (n + n_e)) return;
    int h = idx / (n + n_e), t = idx % (n + n_e);
    int hk = h / g;
    float acc;
    if (t < n) {
        acc = 0.f;
        const float* zr = z_ord + (size_t)t * r_layer;
        const float* qr = qh + (size_t)h * r_layer;
        for (int r = 0; r < r_layer; r++) acc += qr[r] * zr[r];
        float ck = 0.f;
        for (int i = 0; i < d; i++) ck += q[h * d + i] * cK_f[hk * d + i];
        float rm = 0.f;
        const float* rp = rope_m + ((size_t)t * (H_q / g) + hk) * d;
        for (int i = 0; i < d; i++) rm += q[h * d + i] * scale * rp[i];
        acc += ck + rm;
    } else {
        acc = 0.f;
        int te = t - n;
        for (int i = 0; i < d; i++)
            acc += q[h * d + i] * scale * kx[((size_t)hk * n_e + te) * d + i];
    }
    s_all[idx] = acc;
}

// softmax exp2 rows: block per h
__global__ void k_softmax(float* s_all, int H_q, int m) {
    int h = blockIdx.x;
    if (h >= H_q) return;
    float* row = s_all + (size_t)h * m;
    __shared__ float mx, sum;
    if (threadIdx.x == 0) {
        float mxv = row[0];
        for (int i = 1; i < m; i++) mxv = fmaxf(mxv, row[i]);
        mx = mxv;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < m; i += blockDim.x) row[i] = exp2f(row[i] - mx);
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < m; i++) s += row[i];
        sum = s;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < m; i += blockDim.x) row[i] /= sum;
}

// pass2 u accumulation: thread per (h, r): u[h,r] = sum_t p[h,t]*z[t,r]; also cmass
__global__ void k_uacc(const float* probs, const float* z_ord, float* u, float* cmass,
                       int H_q, int r_layer, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_q * r_layer) return;
    int h = idx / r_layer, r = idx % r_layer;
    const float* pc = probs + (size_t)h * m;
    float acc = 0.f;
    for (int t = 0; t < n; t++) acc += pc[t] * z_ord[(size_t)t * r_layer + r];
    u[idx] = acc;
    if (r == 0) {
        float cm = 0.f;
        for (int t = 0; t < n; t++) cm += pc[t];
        cmass[h] = cm;
    }
}

// output: thread per (h, i): oc = (u[h]@WV)*sV + cmass*cV_f + oe
__global__ void k_output(const float* u, const float* WV, const float* sV,
                         const float* cV_f, const float* cmass, const float* probs,
                         const float* vx, float* out, int H_q, int g, int d,
                         int r_layer, int n, int n_e, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_q * d) return;
    int h = idx / d, i = idx % d;
    int hk = h / g;
    const float* wv = WV + (size_t)hk * r_layer * d;
    float acc = 0.f;
    for (int r = 0; r < r_layer; r++) acc += u[(size_t)h * r_layer + r] * wv[(size_t)r * d + i];
    acc *= sV[hk];
    acc += cmass[h] * cV_f[hk * d + i];
    const float* pe = probs + (size_t)h * m + n;
    float oe = 0.f;
    for (int t = 0; t < n_e; t++) oe += pe[t] * vx[((size_t)hk * n_e + t) * d + i];
    out[idx] = acc + oe;
}

#define BT 32
#define RC 64
// block per t-tile (and one head-group pass: all 32 heads in one block, thread = (h,t) pair
// -> 32*32 = 1024 outputs / 256 threads = 4 outputs per thread)
extern "C" __global__ void k_scores_tiled(
        const float* qh, const uint8_t* zsl, const float* q,
        const float* cK_f, const float* rope_m, const float* kx,
        float* s_all, int H_q, int g, int d, int r_layer,
        int n, int n_e, float scale) {
    // shared: unpacked z tile [RC][BT] + qh chunk [H_q][RC]
    __shared__ float zs[RC][BT + 1];
    __shared__ float qs[32][RC + 1];
    int t0 = blockIdx.x * BT;
    int half = r_layer / 2;
    int tid = threadIdx.x;
    // accumulators: 4 outputs per thread: (h, t) with h = tid%32? layout: thread covers
    // fixed (h, tlocal) pairs: idx = tid*4..tid*4+3 over 1024 outputs hmm — simpler:
    // each thread owns outputs where linear output index o = h*BT+tl, o in [tid, 1024) step 256
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int r0 = 0; r0 < r_layer; r0 += RC) {
        // cooperative load+unpack z tile: bytes needed: vars r0..r0+RC -> packed byte index
        // within [0, half): j<half -> byte j; j>=half -> byte j-half. RC=64 chunk may span
        // the even/odd boundary — handle per element.
        // total elements RC*BT/2 bytes... simpler: each of 256 threads unpacks RC*BT/256=8 elems
        for (int e = tid; e < RC * BT; e += 256) {
            int rr = e / BT, tl = e % BT;
            int t = t0 + tl;
            int j = r0 + rr;
            float v = 0.f;
            if (t < n) {
                int byteidx = (j < half) ? j : (j - half);
                uint8_t b = zsl[(size_t)t * half + byteidx];
                v = (float)(((j < half) ? (b & 15) : (b >> 4)) * 2 - 15);
            }
            zs[rr][tl] = v;
        }
        // cooperative load qh chunk [32, RC]
        for (int e = tid; e < 32 * RC; e += 256) {
            int h = e / RC, rr = e % RC;
            qs[h][rr] = qh[(size_t)h * r_layer + r0 + rr];
        }
        __syncthreads();
        // accumulate: thread handles outputs o = tid + k*256, o -> (h=o/BT, tl=o%BT)
        for (int k = 0; k < 4; k++) {
            int o = tid + k * 256;
            if (o >= 32 * BT) break;
            int h = o / BT, tl = o % BT;
            float a = acc[k];
            for (int rr = 0; rr < RC; rr++) a += qs[h][rr] * zs[rr][tl];
            acc[k] = a;
        }
        __syncthreads();
    }
    // write out + add offsets/rope/exact parts (non-GEMM terms, cheap, reuse existing logic)
    int m = n + n_e;
    for (int k = 0; k < 4; k++) {
        int o = tid + k * 256;
        if (o >= 32 * BT) break;
        int h = o / BT, tl = o % BT;
        int t = t0 + tl;
        if (t >= n) continue;
        int hk = h / g;
        float ck = 0.f, rm = 0.f;
        for (int i = 0; i < d; i++) {
            ck += q[h * d + i] * cK_f[hk * d + i];
            rm += q[h * d + i] * scale * rope_m[((size_t)t * (H_q / g) + hk) * d + i];
        }
        s_all[(size_t)h * m + t] = acc[k] + ck + rm;
    }
    // exact-region scores: threads cooperatively cover H_q x n_e (small)
    for (int e = tid; e < 32 * n_e; e += 256) {
        int h = e / n_e, te = e % n_e;
        if (h >= H_q) break;
        int hk = h / g;
        float a = 0.f;
        for (int i = 0; i < d; i++)
            a += q[h * d + i] * scale * kx[((size_t)hk * n_e + te) * d + i];
        s_all[(size_t)h * m + n + te] = a;
    }
}


// tiled pass2: u[h, r] = sum_t p[h,t] * z[t,r] — GEMM [H_q, n] x [n, r_layer].
// block per r-chunk of RC vars; loop t in tiles of BT; shared-unpack z tile.
#define RC2 64
__global__ void k_uacc_tiled(const float* probs, const uint8_t* zsl, float* u, float* cmass,
                             int H_q, int r_layer, int n, int m) {
    __shared__ float zs[BT][RC2 + 1];
    __shared__ float ps[32][BT + 1];
    int r0 = blockIdx.x * RC2;
    int half = r_layer / 2;
    int tid = threadIdx.x;
    // outputs per block: 32h x 64r = 2048; 256 threads -> 8 outputs each
    float acc[8];
    for (int k = 0; k < 8; k++) acc[k] = 0.f;
    for (int t0 = 0; t0 < n; t0 += BT) {
        // load+unpack z tile [BT, RC2]: 32x64/2 bytes packed
        for (int e = tid; e < BT * RC2; e += 256) {
            int tt = e / RC2, rr = e % RC2;
            int t = t0 + tt;
            int j = r0 + rr;
            float v = 0.f;
            if (t < n && j < r_layer) {
                int byteidx = (j < half) ? j : (j - half);
                uint8_t b = zsl[(size_t)t * half + byteidx];
                v = (float)(((j < half) ? (b & 15) : (b >> 4)) * 2 - 15);
            }
            zs[tt][rr] = v;
        }
        // load probs chunk [32, BT]
        for (int e = tid; e < 32 * BT; e += 256) {
            int h = e / BT, tt = e % BT;
            int t = t0 + tt;
            ps[h][tt] = (t < n) ? probs[(size_t)h * m + t] : 0.f;
        }
        __syncthreads();
        for (int k = 0; k < 8; k++) {
            int o = tid + k * 256;
            if (o >= 32 * RC2) break;
            int h = o / RC2, rr = o % RC2;
            float a = acc[k];
            int tmax = min(BT, n - t0);
            for (int tt = 0; tt < tmax; tt++) a += ps[h][tt] * zs[tt][rr];
            acc[k] = a;
        }
        __syncthreads();
    }
    for (int k = 0; k < 8; k++) {
        int o = tid + k * 256;
        if (o >= 32 * RC2) break;
        int h = o / RC2, rr = o % RC2;
        if (r0 + rr < r_layer) u[(size_t)h * r_layer + r0 + rr] = acc[k];
    }
    if (blockIdx.x == 0 && tid < 32) {
        float cm = 0.f;
        for (int t = 0; t < n; t++) cm += probs[(size_t)tid * m + t];
        cmass[tid] = cm;
    }
}

static float* dcopy(const float* h, size_t n) {
    float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemcpy(p, h, n * 4, cudaMemcpyHostToDevice));
    return p;
}
static uint8_t* dcopy8(const uint8_t* h, size_t n) {
    uint8_t* p; CK(cudaMalloc(&p, n)); CK(cudaMemcpy(p, h, n, cudaMemcpyHostToDevice));
    return p;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: proto_cuda CAPTUREDIR [bench]\n"); return 2; }
    std::string dir = argv[1];
    bool bench = argc > 2;
    std::ifstream in(dir + "/manifest.flat");
    if (!in) { fprintf(stderr, "no manifest.flat\n"); return 2; }
    int H_q = 0, H_kv = 0, d = 0, r_layer = 0;
    struct LConst { int g2, s2; std::map<std::string, Tensor> t; };
    std::map<int, LConst> layers;
    struct Cap { std::string tag; int layer; std::map<std::string, Tensor> t; };
    std::vector<Cap> caps;
    std::string line;
    while (std::getline(in, line)) {
        std::stringstream ls(line); std::string kind; ls >> kind;
        if (kind == "codec") { double th; ls >> H_q >> H_kv >> d >> r_layer >> th; }
        else if (kind == "layer") { int li, g2, s2; ls >> li >> g2 >> s2; layers[li].g2 = g2; layers[li].s2 = s2; }
        else if (kind == "cten") {
            int li; std::string nm, fl, sh, dt; ls >> li >> nm >> fl >> sh >> dt;
            load_bin(dir + "/" + fl, sh, dt, layers[li].t[nm]);
        } else if (kind == "cap") { Cap c; int nn; ls >> c.tag >> c.layer >> nn; caps.push_back(c); }
        else if (kind == "ten") {
            std::string tag, tk, fl, sh, dt; ls >> tag >> tk >> fl >> sh >> dt;
            for (auto& c : caps) if (c.tag == tag) load_bin(dir + "/" + fl, sh, dt, c.t[tk]);
        }
    }
    printf("proto: H_q=%d d=%d r_layer=%d caps=%zu\n", H_q, d, r_layer, caps.size());
    float scale = 1.4426950408889634f / sqrtf((float)d);

    int npass = 0, ncap = 0;
    double worst = 0;
    for (auto& c : caps) {
        LConst& lc = layers[c.layer];
        Tensor &q = c.t["q"], &zp = c.t["zp"], &kx = c.t["kx"], &vx = c.t["vx"],
               &rope_m = c.t["rope_m"], &ref = c.t["out_ref"];
        int n = zp.shape[0], stride = zp.shape[1], n_e = kx.shape[1];
        int g2 = lc.g2, b2 = r_layer / 2 - g2, m = n + n_e, g = H_q / H_kv;
        // device copies
        float* dq = dcopy(q.f.data(), q.f.size());
        uint8_t* dzp = dcopy8(zp.u8.data(), zp.u8.size());
        float* dkx = dcopy(kx.f.data(), kx.f.size());
        float* dvx = dcopy(vx.f.data(), vx.f.size());
        float* drope = dcopy(rope_m.f.data(), rope_m.f.size());
        float* dWK = dcopy(lc.t["WK"].f.data(), lc.t["WK"].f.size());
        float* dWV = dcopy(lc.t["WV"].f.data(), lc.t["WV"].f.size());
        float* dsK = dcopy(lc.t["sK"].f.data(), lc.t["sK"].f.size());
        float* dsV = dcopy(lc.t["sV"].f.data(), lc.t["sV"].f.size());
        float* dcK = dcopy(lc.t["cK_f"].f.data(), lc.t["cK_f"].f.size());
        float* dcV = dcopy(lc.t["cV_f"].f.data(), lc.t["cV_f"].f.size());
        uint8_t* dzsl; CK(cudaMalloc(&dzsl, (size_t)n * (g2 + b2)));
        float* dzord; CK(cudaMalloc(&dzord, (size_t)n * r_layer * 4));
        float* dqh; CK(cudaMalloc(&dqh, (size_t)H_q * r_layer * 4));
        float* ds; CK(cudaMalloc(&ds, (size_t)H_q * m * 4));
        float* du; CK(cudaMalloc(&du, (size_t)H_q * r_layer * 4));
        float* dcm; CK(cudaMalloc(&dcm, H_q * 4));
        float* dout; CK(cudaMalloc(&dout, (size_t)H_q * d * 4));

        cudaEvent_t ev[10];
        for (int i = 0; i < 10; i++) cudaEventCreate(&ev[i]);
        auto run = [&]() {
            cudaEventRecord(ev[0]);
            k_slice<<<n, 128>>>(dzp, dzsl, n, stride, g2, lc.s2, b2);
            cudaEventRecord(ev[1]);
            int nb = (n * (r_layer / 2) + 255) / 256;
            k_unpack<<<nb, 256>>>(dzsl, dzord, n, r_layer);
            cudaEventRecord(ev[2]);
            k_qfold<<<(H_q * r_layer + 255) / 256, 256>>>(dq, dWK, dsK, dqh, H_q, g, d, r_layer);
            cudaEventRecord(ev[3]);
            k_scores_tiled<<<(n + BT - 1) / BT, 256>>>(dqh, dzsl, dq, dcK, drope, dkx, ds,
                                                     H_q, g, d, r_layer, n, n_e, scale);
            cudaEventRecord(ev[4]);
            k_softmax<<<H_q, 256>>>(ds, H_q, m);
            cudaEventRecord(ev[5]);
            cudaEventRecord(ev[6]);
            k_uacc_tiled<<<r_layer / RC2, 256>>>(ds, dzsl, du, dcm, H_q, r_layer, n, m);
            cudaEventRecord(ev[7]);
            k_output<<<(H_q * d + 255) / 256, 256>>>(du, dWV, dsV, dcV, dcm, ds, dvx, dout,
                                                     H_q, g, d, r_layer, n, n_e, m);
            cudaEventRecord(ev[8]);
        };
        run();
        CK(cudaDeviceSynchronize());
        std::vector<float> out(H_q * d);
        CK(cudaMemcpy(out.data(), dout, H_q * d * 4, cudaMemcpyDeviceToHost));
        double maxabs = 0, dot = 0, na = 0, nb2 = 0;
        for (int i = 0; i < H_q * d; i++) {
            double df = fabs(out[i] - ref.f[i]);
            maxabs = df > maxabs ? df : maxabs;
            dot += out[i] * ref.f[i]; na += out[i] * out[i]; nb2 += ref.f[i] * ref.f[i];
        }
        double cos = dot / (sqrt(na) * sqrt(nb2) + 1e-12);
        bool pass = maxabs < 1e-3;
        ncap++; npass += pass; worst = maxabs > worst ? maxabs : worst;
        printf("%-24s maxabs=%.3e cos=%.8f %s\n", c.tag.c_str(), maxabs, cos, pass ? "PASS" : "FAIL");

        if (bench && n >= 400) {
            for (int i = 0; i < 3; i++) run();
            CK(cudaDeviceSynchronize());
            auto t0 = std::chrono::high_resolution_clock::now();
            int iters = 20;
            for (int i = 0; i < iters; i++) run();
            CK(cudaDeviceSynchronize());
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            printf("  bench %s: %.3f ms/step/layer (n=%d) -> x36 layers = %.1f ms/step, %.0f tok/s attn-only ceiling\n",
                   c.tag.c_str(), ms, n, ms * 36, 1000.0 / (ms * 36));
            const char* names[7] = {"slice", "unpack", "qfold", "scores", "softmax", "uacc", "output"};
            for (int i = 0; i < 7; i++) {
                float em; cudaEventElapsedTime(&em, ev[i], ev[i + 1]);
                printf("    %-8s %.3f ms\n", names[i], em);
            }
        }
        cudaFree(dq); cudaFree(dzp); cudaFree(dkx); cudaFree(dvx); cudaFree(drope);
        cudaFree(dWK); cudaFree(dWV); cudaFree(dsK); cudaFree(dsV); cudaFree(dcK); cudaFree(dcV);
        cudaFree(dzsl); cudaFree(dzord); cudaFree(dqh); cudaFree(ds); cudaFree(du);
        cudaFree(dcm); cudaFree(dout);
    }
    printf("PROTO-%s worst=%.3e %d/%d\n", npass == ncap && ncap ? "OK" : "FAIL", worst, npass, ncap);
    return npass == ncap && ncap ? 0 : 1;
}
