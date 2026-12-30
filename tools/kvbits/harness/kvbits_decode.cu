// kvbits_decode.cu - Pascal (sm_61) two-pass coded-attention decode kernels.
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
// grouped-query implementation. One block owns one KV head (plus a token
// split), so the packed byte stream is read once per group instead of once
// per query head. The code dot products use the exact algebraic form
//   qe*(2*x-15) + qo*(2*y-15)
//     = (2*qe)*x + (2*qo)*y - 15*(qe+qo)
// so the inner loops need one fp32 FMA per nibble; the constant term is
// folded into the per-query bias (scores) or reconstructed with the coded
// mass (values).
// ===================================================================
#define MAXG 16


// Per query head: fold q through WK into byte-pair order, build the constant
// score bias, and write the exact sink/window scores. qhp is a float2 array
// [H_q, half] with (.x,.y) = 2*qh[even], 2*qh[odd].
__global__ void kvbits_fold(
        const float* __restrict__ q,
        const float* __restrict__ kx,
        const float* __restrict__ WK,
        const float* __restrict__ sK,
        const float* __restrict__ cK_f,
        const float* __restrict__ mu,
        float* __restrict__ qhp,
        float* __restrict__ bias,
        float* __restrict__ s_all,
        int d, int r_layer, int half, int g,
        int n, int n_e, int has_rope, float scale)
{
    const int h = blockIdx.x, kvh = h / g;
    const int tid = threadIdx.x;
    __shared__ float qs[MAX_D];
    __shared__ float red[NT];
    __shared__ float qsum_s;

    for (int i = tid; i < d; i += NT) qs[i] = q[(size_t)h * d + i];
    __syncthreads();

    const float sk = sK[kvh];
    const float* wk = WK + (size_t)kvh * d * r_layer;
    float qspart = 0.f;
    for (int bidx = tid; bidx < half; bidx += NT) {
        float ae = 0.f, ao = 0.f;
        for (int i = 0; i < d; i++) {
            const float qq = qs[i] * sk;
            const float* wr = wk + (size_t)i * r_layer;
            ae += qq * wr[bidx];
            ao += qq * wr[half + bidx];
        }
        ((float2*)qhp)[(size_t)h * half + bidx] = make_float2(2.f * ae, 2.f * ao);
        qspart += ae + ao;
    }

    float ckpart = 0.f;
    const float* ckf = cK_f + (size_t)kvh * d;
    const float* mup = mu + (size_t)kvh * d;
    for (int i = tid; i < d; i += NT)
        ckpart += qs[i] * (ckf[i] + (has_rope ? 0.f : scale * mup[i]));

    red[tid] = qspart;
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid == 0) qsum_s = red[0];
    __syncthreads();
    red[tid] = ckpart;
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid == 0) bias[h] = red[0] - 15.f * qsum_s;

    for (int te = tid; te < n_e; te += NT) {
        const float* kr = kx + ((size_t)kvh * n_e + te) * d;
        float acc = 0.f;
        for (int i = 0; i < d; i++) acc += qs[i] * scale * kr[i];
        s_all[(size_t)h * (n + n_e) + n + te] = acc;
    }
}

// Coded scores for all G query heads of one KV head. Each warp owns pairs of
// tokens; lanes split the byte dimension. The byte is loaded once and reused
// for every query head in the GQA group. VECSLICE selects the contiguous-slice
// fast path (logical byte index == physical byte index).
template<int G, bool VECSLICE>
__global__ void kvbits_score_coded(
        const float* __restrict__ q,
        const uint8_t* __restrict__ zp,
        const float* __restrict__ rope_m,
        const float* __restrict__ qhp,
        const float* __restrict__ bias,
        float* __restrict__ s_all,
        int d, int half, int g,
        int n, int n_e, int stride, int g2, int s2,
        int nsplit, float scale)
{
    const int kvh = blockIdx.x, split = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    extern __shared__ float smem[];
    float2* qps = (float2*)smem;              // [g, half]
    float* qsc = smem + (size_t)g * half * 2; // [g, d], scaled

    const float2* qsrc = ((const float2*)qhp) + (size_t)kvh * g * half;
    if (VECSLICE) {
        // Vector-lane order inside each 128-byte chunk: byte lane*4+jj is
        // stored at jj*32+lane, making the compute-side float2 shared loads
        // conflict-free across lanes. Tail bytes keep their scalar order.
        const int nvcopy = half / 128 * 128;
        for (int i = tid; i < g * half; i += NT) {
            const int hh = i / half, b = i - hh * half;
            int bo = b;
            if (b < nvcopy) {
                const int cv = b >> 7, rb = b & 127;
                bo = (cv << 7) + (rb & 3) * 32 + (rb >> 2);
            }
            qps[hh * half + bo] = qsrc[i];
        }
    } else {
        for (int i = tid; i < g * half; i += NT) qps[i] = qsrc[i];
    }
    if (rope_m) {
        for (int i = tid; i < g * d; i += NT) {
            const int hh = i / d;
            qsc[i] = q[((size_t)kvh * g + hh) * d + (i - hh * d)] * scale;
        }
    }
    __syncthreads();

    const int chunk = (n + nsplit - 1) / nsplit;
    const int tstart = split * chunk;
    const int tend = min(n, tstart + chunk);
    const int nchunk = half / 32;
    const int H_kv = gridDim.x;
    const int rown = n + n_e;

    constexpr int NV = 2;
    constexpr int TSTEP = 8 * NV;
    for (int t = tstart + warp; t < tend; t += TSTEP) {
        float acc[NV][G], ro[NV][G];
        #pragma unroll
        for (int tv = 0; tv < NV; tv++)
            #pragma unroll
            for (int hh = 0; hh < G; hh++) { acc[tv][hh] = 0.f; ro[tv][hh] = 0.f; }

        if (VECSLICE) {
            // Several tokens share one loaded q operand in the inner loop,
            // reducing shared-memory pressure per token.
            const int nvec = half / 128;
            for (int cv = 0; cv < nvec; cv++) {
                const int b0 = cv * 128 + lane * 4;
                uint32_t pack[NV];
                #pragma unroll
                for (int tv = 0; tv < NV; tv++) {
                    const int tt = t + 8 * tv;
                    pack[tv] = (tt < tend) ?
                        __ldg((const uint32_t*)(zp + (size_t)tt * stride + b0)) : 0u;
                }
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    float lo[NV], hi[NV];
                    #pragma unroll
                    for (int tv = 0; tv < NV; tv++) {
                        const uint32_t byte = (pack[tv] >> (8 * jj)) & 255u;
                        lo[tv] = (float)(byte & 15u);
                        hi[tv] = (float)(byte >> 4);
                    }
                    #pragma unroll
                    for (int hh = 0; hh < G; hh++) {
                        const float2 qv = qps[hh * half + cv * 128 + jj * 32 + lane];
                        #pragma unroll
                        for (int tv = 0; tv < NV; tv++) {
                            acc[tv][hh] = fmaf(qv.x, lo[tv], acc[tv][hh]);
                            acc[tv][hh] = fmaf(qv.y, hi[tv], acc[tv][hh]);
                        }
                    }
                }
            }
            for (int b = nvec * 128 + lane; b < half; b += 32) {
                uint8_t byte[NV];
                #pragma unroll
                for (int tv = 0; tv < NV; tv++) {
                    const int tt = t + 8 * tv;
                    byte[tv] = (tt < tend) ? __ldg(zp + (size_t)tt * stride + b) : 0;
                }
                float lo[NV], hi[NV];
                #pragma unroll
                for (int tv = 0; tv < NV; tv++) {
                    lo[tv] = (float)(byte[tv] & 15);
                    hi[tv] = (float)(byte[tv] >> 4);
                }
                #pragma unroll
                for (int hh = 0; hh < G; hh++) {
                    const float2 qv = qps[hh * half + b];
                    #pragma unroll
                    for (int tv = 0; tv < NV; tv++) {
                        acc[tv][hh] = fmaf(qv.x, lo[tv], acc[tv][hh]);
                        acc[tv][hh] = fmaf(qv.y, hi[tv], acc[tv][hh]);
                    }
                }
            }
        } else {
            #pragma unroll 4
            for (int c = 0; c < nchunk; c++) {
                const int b = c * 32 + lane;
                const int raw = s2 + (b - g2);
                const int wrap = (raw >= stride) ? (stride - g2) : 0;
                const int bi = (b < g2) ? b : raw - wrap;
                uint8_t byte[NV];
                float lo[NV], hi[NV];
                #pragma unroll
                for (int tv = 0; tv < NV; tv++) {
                    const int tt = t + 8 * tv;
                    byte[tv] = (tt < tend) ? __ldg(zp + (size_t)tt * stride + bi) : 0;
                    lo[tv] = (float)(byte[tv] & 15);
                    hi[tv] = (float)(byte[tv] >> 4);
                }
                #pragma unroll
                for (int hh = 0; hh < G; hh++) {
                    const float2 qv = qps[hh * half + b];
                    #pragma unroll
                    for (int tv = 0; tv < NV; tv++) {
                        acc[tv][hh] = fmaf(qv.x, lo[tv], acc[tv][hh]);
                        acc[tv][hh] = fmaf(qv.y, hi[tv], acc[tv][hh]);
                    }
                }
            }
        }

        if (rope_m) {
            #pragma unroll
            for (int tv = 0; tv < NV; tv++) {
                const int tt = min(t + 8 * tv, tend - 1);
                const float* rp = rope_m + ((size_t)tt * H_kv + kvh) * d;
                for (int i = lane; i < d; i += 32) {
                    const float rv = rp[i];
                    #pragma unroll
                    for (int hh = 0; hh < G; hh++)
                        ro[tv][hh] = fmaf(qsc[hh * d + i], rv, ro[tv][hh]);
                }
            }
        }

        #pragma unroll
        for (int tv = 0; tv < NV; tv++) {
            const int tt = t + 8 * tv;
            #pragma unroll
            for (int hh = 0; hh < G; hh++) {
                float sc = acc[tv][hh] + ro[tv][hh];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sc += __shfl_xor_sync(0xffffffffu, sc, off);
                if (lane == 0 && tt < tend) {
                    const int h = kvh * g + hh;
                    s_all[(size_t)h * rown + tt] = sc + bias[h];
                }
            }
        }
    }
}

// Normalize the concatenated score rows in-place to probabilities and record
// the coded mass (sum of the first n entries) for the value algebra.
__global__ void kvbits_softmax_norm(
        float* __restrict__ s_all,
        float* __restrict__ m_out,
        float* __restrict__ sum_out,
        float* __restrict__ cmass,
        int n, int n_e)
{
    const int tid = threadIdx.x;
    const int len = n + n_e;
    float* row = s_all + (size_t)blockIdx.x * len;
    __shared__ float red[NT];
    __shared__ float mx, invsum;

    // Online per-thread max/sum, then one cross-thread rescale. This avoids
    // the unnormalized-probability write and re-read of the simpler three-pass
    // softmax; the row is written only once, in normalized form.
    float m = -INFINITY, sm = 0.f;
    for (int i = tid; i < len; i += NT) {
        const float x = row[i];
        if (x > m) {
            sm = sm * exp2f(m - x) + 1.f;
            m = x;
        } else {
            sm += exp2f(x - m);
        }
    }
    red[tid] = m;
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    if (tid == 0) mx = red[0];
    __syncthreads();
    const float mf = mx;

    red[tid] = sm * exp2f(m - mf);
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        sum_out[blockIdx.x] = red[0];
        m_out[blockIdx.x] = mf;
        invsum = 1.f / red[0];
    }
    __syncthreads();
    const float inv = invsum;

    float cm = 0.f;
    for (int i = tid; i < len; i += NT) {
        const float pv = exp2f(row[i] - mf) * inv;
        row[i] = pv;
        if (i < n) cm += pv;
    }
    red[tid] = cm;
    __syncthreads();
    for (int off = NT / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid == 0) cmass[blockIdx.x] = red[0];
}

// Coded value accumulation for one KV head/token split. Warps own disjoint
// 32-byte chunks of the layer slice, so there is no cross-warp race and no
// duplicated byte load inside the block. The stored partials are the raw
// nibble moments sum_t p*x; kvbits_output converts them with the coded mass.
template<int G, int CMAX>
__global__ void kvbits_accum_coded(
        const uint8_t* __restrict__ zp,
        const float* __restrict__ probs,
        float* __restrict__ part_u,       // [split, H_q, r_layer]
        int half, int r_layer,
        int n, int n_e, int stride, int g2, int s2, int nsplit)
{
    const int kvh = blockIdx.x, split = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nwarp = blockDim.x >> 5;
    const int chunk = (n + nsplit - 1) / nsplit;
    const int tstart = split * chunk;
    const int tend = min(n, tstart + chunk);
    const int nchunk = half / 32;
    const int rown = n + n_e;
    const int H_q = gridDim.x * G;
    const int TILE = 128;
    __shared__ float ps[128 * MAXG];

    float ue[CMAX][G], uo[CMAX][G];
    #pragma unroll
    for (int c = 0; c < CMAX; c++)
        #pragma unroll
        for (int hh = 0; hh < G; hh++) { ue[c][hh] = 0.f; uo[c][hh] = 0.f; }

    for (int base = tstart; base < tend; base += TILE) {
        const int tw = min(TILE, tend - base);
        // All warps consume the same token stream. Stage a tile of the G
        // probability rows once per block instead of having every lane in
        // every warp re-load the same broadcast values from global memory.
        for (int idx = tid; idx < G * TILE; idx += blockDim.x) {
            const int hh = idx >> 7, ti = idx & 127;
            const int t = base + ti;
            ps[idx] = (ti < tw) ? probs[(size_t)(kvh * G + hh) * rown + t] : 0.f;
        }
        __syncthreads();

        for (int ti = 0; ti < tw; ti++) {
            const int t = base + ti;
            float p[G];
            #pragma unroll
            for (int hh = 0; hh < G; hh++) p[hh] = ps[hh * TILE + ti];

            #pragma unroll
            for (int cj = 0; cj < CMAX; cj++) {
                const int c = warp + nwarp * cj;
                if (c < nchunk) {
                    const int b = c * 32 + lane;
                    const int raw = s2 + (b - g2);
                    const int wrap = (raw >= stride) ? (stride - g2) : 0;
                    const int bi = (b < g2) ? b : raw - wrap;
                    const uint8_t byte = __ldg(zp + (size_t)t * stride + bi);
                    const float lo = (float)(byte & 15);
                    const float hi = (float)(byte >> 4);
                    #pragma unroll
                    for (int hh = 0; hh < G; hh++) {
                        ue[cj][hh] = fmaf(p[hh], lo, ue[cj][hh]);
                        uo[cj][hh] = fmaf(p[hh], hi, uo[cj][hh]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int cj = 0; cj < CMAX; cj++) {
        const int c = warp + nwarp * cj;
        if (c < nchunk) {
            const int b = c * 32 + lane;
            #pragma unroll
            for (int hh = 0; hh < G; hh++) {
                const int h = kvh * G + hh;
                float* dst = part_u + ((size_t)split * H_q + h) * r_layer;
                dst[b] = ue[cj][hh];
                dst[half + b] = uo[cj][hh];
            }
        }
    }
}

// Vectorized contiguous-slice variant of the coded value accumulation.
// One warp owns a 128-byte chunk; each lane owns four consecutive bytes.
template<int G, int CMAX>
__global__ void kvbits_accum_coded_vec(
        const uint8_t* __restrict__ zp,
        const float* __restrict__ probs,
        float* __restrict__ part_u,
        int half, int r_layer,
        int n, int n_e, int stride, int nsplit)
{
    const int kvh = blockIdx.x, split = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nwarp = blockDim.x >> 5;
    const int chunk = (n + nsplit - 1) / nsplit;
    const int tstart = split * chunk;
    const int tend = min(n, tstart + chunk);
    const int nvchunk = half / 128;
    const int rown = n + n_e;
    const int H_q = gridDim.x * G;
    const int TILE = 128;
    __shared__ float ps[128 * MAXG];

    float ue[CMAX][4][G], uo[CMAX][4][G];
    #pragma unroll
    for (int c = 0; c < CMAX; c++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int hh = 0; hh < G; hh++) { ue[c][j][hh] = 0.f; uo[c][j][hh] = 0.f; }

    for (int base = tstart; base < tend; base += TILE) {
        const int tw = min(TILE, tend - base);
        for (int idx = tid; idx < G * TILE; idx += blockDim.x) {
            const int hh = idx >> 7, ti = idx & 127;
            const int t = base + ti;
            ps[idx] = (ti < tw) ? probs[(size_t)(kvh * G + hh) * rown + t] : 0.f;
        }
        __syncthreads();

        for (int ti = 0; ti < tw; ti++) {
            const int t = base + ti;
            float p[G];
            #pragma unroll
            for (int hh = 0; hh < G; hh++) p[hh] = ps[hh * TILE + ti];

            #pragma unroll
            for (int cj = 0; cj < CMAX; cj++) {
                const int vc = warp + nwarp * cj;
                if (vc < nvchunk) {
                    const int b0 = vc * 128 + lane * 4;
                    const uint32_t pack = __ldg((const uint32_t*)(zp + (size_t)t * stride + b0));
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const uint32_t byte = (pack >> (8 * j)) & 255u;
                        const float lo = (float)(byte & 15u);
                        const float hi = (float)(byte >> 4);
                        #pragma unroll
                        for (int hh = 0; hh < G; hh++) {
                            ue[cj][j][hh] = fmaf(p[hh], lo, ue[cj][j][hh]);
                            uo[cj][j][hh] = fmaf(p[hh], hi, uo[cj][j][hh]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int cj = 0; cj < CMAX; cj++) {
        const int vc = warp + nwarp * cj;
        if (vc < nvchunk) {
            const int b0 = vc * 128 + lane * 4;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                #pragma unroll
                for (int hh = 0; hh < G; hh++) {
                    const int h = kvh * G + hh;
                    float* dst = part_u + ((size_t)split * H_q + h) * r_layer;
                    dst[b0 + j] = ue[cj][j][hh];
                    dst[half + b0 + j] = uo[cj][j][hh];
                }
            }
        }
    }
}

// Sum token-split partials, reconstruct z = 2*x - 15 with the coded mass,
// fold through W_V, and add the exact sink/window output.
__global__ void kvbits_output(
        const float* __restrict__ part_u,
        const float* __restrict__ probs,
        const float* __restrict__ cmass,
        const float* __restrict__ vx,
        const float* __restrict__ WV,
        const float* __restrict__ sV,
        const float* __restrict__ cV_f,
        float* __restrict__ out,
        int d, int r_layer, int g,
        int n, int n_e, int nsplit)
{
    const int h = blockIdx.x, kvh = h / g;
    const int tid = threadIdx.x;
    const int H_q = gridDim.x;
    __shared__ float us[MAX_R];
    __shared__ float pex[MAX_NE];
    __shared__ float red[NT];

    const float cm = cmass[h];
    for (int r = tid; r < r_layer; r += NT) {
        float raw = 0.f;
        for (int sp = 0; sp < nsplit; sp++)
            raw += part_u[((size_t)sp * H_q + h) * r_layer + r];
        us[r] = 2.f * raw - 15.f * cm;
    }
    for (int te = tid; te < n_e; te += NT)
        pex[te] = probs[(size_t)h * (n + n_e) + n + te];
    __syncthreads();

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
        float oc = (red[tid] + red[tid + d]) * sV[kvh] + cm * cV_f[kvh * d + tid];
        const float* vr = vx + (size_t)kvh * n_e * d;
        float oe = 0.f;
        for (int te = 0; te < n_e; te++) oe += pex[te] * vr[(size_t)te * d + tid];
        out[h * d + tid] = oc + oe;
    }
}

// ---- host wrapper: one decode step, optimized launch pipeline ----
struct DecodeBufs {
    float *dq, *dkx_e, *dvx_e, *drope, *dWK, *dWV, *dsK, *dsV, *dcK, *dcV, *dmu;
    float *ds_all, *dm, *dsum, *dout;
    float *dqhp, *dbias, *dcmass, *dpart_u;
    uint8_t *dzp;
};

static int kvbits_nsplit(int H_kv, int n) {
    const int target_blocks = H_kv >= 4 ? 512 : 256;
    const int want = max(1, target_blocks / H_kv);
    const int cap = max(1, (n + 127) / 128);
    return min(want, cap);
}

static void decode_launch(const DecodeParams& p, const DecodeBufs& b, float scale,
                          cudaStream_t stream = 0) {
    const int g = p.H_q / p.H_kv;
    const int half = p.r_layer / 2;
    const int nsplit = kvbits_nsplit(p.H_kv, p.n_coded);

    kvbits_fold<<<p.H_q, NT, 0, stream>>>(
        b.dq, b.dkx_e, b.dWK, b.dsK, b.dcK, b.dmu, b.dqhp, b.dbias, b.ds_all,
        p.d, p.r_layer, half, g,
        p.n_coded, p.n_exact, b.drope != nullptr, scale);

    const dim3 gs(p.H_kv, nsplit);
    size_t shmem = (size_t)g * half * 2 * 4;
    if (b.drope) shmem += (size_t)g * p.d * 4;
    const bool vecslice = p.s2 == p.g2 && (p.stride & 3) == 0;
    if (g == 4 && vecslice) {
        kvbits_score_coded<4, true><<<gs, NT, shmem, stream>>>(
            b.dq, b.dzp, b.drope, b.dqhp, b.dbias, b.ds_all,
            p.d, half, g, p.n_coded, p.n_exact, p.stride, p.g2, p.s2, nsplit, scale);
    } else if (g == 4) {
        kvbits_score_coded<4, false><<<gs, NT, shmem, stream>>>(
            b.dq, b.dzp, b.drope, b.dqhp, b.dbias, b.ds_all,
            p.d, half, g, p.n_coded, p.n_exact, p.stride, p.g2, p.s2, nsplit, scale);
    } else if (g == 16 && vecslice) {
        kvbits_score_coded<16, true><<<gs, NT, shmem, stream>>>(
            b.dq, b.dzp, b.drope, b.dqhp, b.dbias, b.ds_all,
            p.d, half, g, p.n_coded, p.n_exact, p.stride, p.g2, p.s2, nsplit, scale);
    } else if (g == 16) {
        kvbits_score_coded<16, false><<<gs, NT, shmem, stream>>>(
            b.dq, b.dzp, b.drope, b.dqhp, b.dbias, b.ds_all,
            p.d, half, g, p.n_coded, p.n_exact, p.stride, p.g2, p.s2, nsplit, scale);
    } else {
        fprintf(stderr, "unsupported grouped score g=%d\n", g);
        exit(1);
    }

    kvbits_softmax_norm<<<p.H_q, NT, 0, stream>>>(
        b.ds_all, b.dm, b.dsum, b.dcmass, p.n_coded, p.n_exact);

    const dim3 ga(p.H_kv, nsplit);
    const int nchunk = half / 32;
    const int nwpass = max(1, min(8, nchunk));
    const int cmax = (nchunk + nwpass - 1) / nwpass;
    const int pass2_threads = nwpass * 32;
    const bool vecslice2 = p.s2 == p.g2 && (p.stride & 3) == 0 && (half & 127) == 0;
    if (g == 4 && vecslice2 && half / 128 <= 8) {
        const int nwv = max(1, min(8, half / 128));
        kvbits_accum_coded_vec<4, 1><<<ga, nwv * 32, 0, stream>>>(
            b.dzp, b.ds_all, b.dpart_u, half, p.r_layer,
            p.n_coded, p.n_exact, p.stride, nsplit);
    } else if (g == 4 && cmax == 3) {
        kvbits_accum_coded<4, 3><<<ga, pass2_threads, 0, stream>>>(
            b.dzp, b.ds_all, b.dpart_u, half, p.r_layer,
            p.n_coded, p.n_exact, p.stride, p.g2, p.s2, nsplit);
    } else if (g == 16 && cmax == 1) {
        kvbits_accum_coded<16, 1><<<ga, pass2_threads, 0, stream>>>(
            b.dzp, b.ds_all, b.dpart_u, half, p.r_layer,
            p.n_coded, p.n_exact, p.stride, p.g2, p.s2, nsplit);
    } else {
        fprintf(stderr, "unsupported grouped geometry g=%d cmax=%d\n", g, cmax);
        exit(1);
    }

    kvbits_output<<<p.H_q, NT, 0, stream>>>(
        b.dpart_u, b.ds_all, b.dcmass, b.dvx_e, b.dWV, b.dsV, b.dcV, b.dout,
        p.d, p.r_layer, g, p.n_coded, p.n_exact, nsplit);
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
        CK(cudaMalloc(&b.dqhp, (size_t)M.H_q * M.r_layer * 4));
        CK(cudaMalloc(&b.dbias, M.H_q * 4));
        CK(cudaMalloc(&b.dcmass, M.H_q * 4));
        CK(cudaMalloc(&b.dpart_u, (size_t)kvbits_nsplit(M.H_kv, n) * M.H_q * M.r_layer * 4));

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
        cudaFree(b.dqhp); cudaFree(b.dbias); cudaFree(b.dcmass); cudaFree(b.dpart_u);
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
    CK(cudaMalloc(&b.dqhp, (size_t)H_q * r_layer * 4));
    CK(cudaMalloc(&b.dbias, H_q * 4));
    CK(cudaMalloc(&b.dcmass, H_q * 4));
    CK(cudaMalloc(&b.dpart_u, (size_t)kvbits_nsplit(H_kv, n_test) * H_q * r_layer * 4));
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
    cudaFree(b.dqhp); cudaFree(b.dbias); cudaFree(b.dcmass); cudaFree(b.dpart_u);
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