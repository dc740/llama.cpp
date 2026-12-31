#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "attn-kvbits.cuh"
#include "convert.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#define KVBITS_NT       256
#define KVBITS_MAX_R    1536
#define KVBITS_MAX_HALF (KVBITS_MAX_R/2)
#define KVBITS_MAX_D    256
#define KVBITS_MAX_NE   1024
#define KVBITS_MAXG     16

using kvbits_half_t = half;

static __device__ __forceinline__ int32_t kvbits_meta_at(
        const int32_t * meta, int row, int col, size_t nb0, size_t nb1) {
    return *(const int32_t *)((const char *) meta + row*nb0 + col*nb1);
}

static __device__ __forceinline__ int32_t kvbits_byte_idx_at(
        const int32_t * byte_idx, int i, size_t nb0) {
    return *(const int32_t *)((const char *) byte_idx + i*nb0);
}

template<ggml_type type>
static __device__ __forceinline__ float kvbits_load_weight(const char * ptr) {
    static_assert(type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    if constexpr (type == GGML_TYPE_F16) {
        return __half2float(*(const kvbits_half_t *) ptr);
    } else {
        return *(const float *) ptr;
    }
}

static __device__ __forceinline__ void kvbits_read_meta(
        const int32_t * meta, size_t nb0, size_t nb1, int token,
        int & col, int & stream, int & n_coded) {
    const int seq_col = kvbits_meta_at(meta, token, 0, nb0, nb1);
    col     = 1 + seq_col;
    stream  = kvbits_meta_at(meta, 0, col, nb0, nb1);
    n_coded = kvbits_meta_at(meta, 1, col, nb0, nb1);
}

// Fold one query token through W_K, write the grouped byte-pair queries,
// the folded constant bias, and the exact-cache scores.
template<ggml_type wt>
static __global__ void kvbits_fold_kernel(
        const float * __restrict__ q,
        const float * __restrict__ kex,
        const char * __restrict__ wk,
        const float * __restrict__ cparams,
        const char * __restrict__ mask,
        const bool mask_f16,
        const int32_t * __restrict__ meta,
        const size_t meta_nb0,
        const size_t meta_nb1,
        float2 * __restrict__ qhp,
        float * __restrict__ bias,
        float * __restrict__ scores,
        const int token,
        const int d,
        const int r_layer,
        const int half,
        const int gqa,
        const int n_head_kv,
        const int n_kv,
        const int64_t row_stride,
        const size_t q_nb1,
        const size_t q_nb2,
        const size_t wk_nb0,
        const size_t wk_nb1,
        const size_t wk_nb2,
        const size_t mask_nb0,
        const size_t mask_nb1,
        const float scale2,
        const float log2e) {
    const int h   = blockIdx.x;
    const int hk  = h/gqa;
    const int tid = threadIdx.x;

    int meta_col, stream, n_coded;
    kvbits_read_meta(meta, meta_nb0, meta_nb1, token, meta_col, stream, n_coded);

    __shared__ float qs[KVBITS_MAX_D];
    __shared__ float red[KVBITS_NT];
    __shared__ float qsum_s;

    const float * qp = (const float *) ((const char *) q + token*q_nb1 + h*q_nb2);
    for (int i = tid; i < d; i += KVBITS_NT) {
        qs[i] = qp[i];
    }
    __syncthreads();

    const int64_t np_ck = 2*n_head_kv + 2;
    const float wk_scale = cparams[hk];
    const float k_scale  = cparams[2*n_head_kv];
    const float * ck_eff = cparams + np_ck + hk*d;

    const char * wk_base = wk + hk*wk_nb2;
    float qspart = 0.0f;
    for (int b = tid; b < half; b += KVBITS_NT) {
        float ae = 0.0f;
        float ao = 0.0f;
        for (int i = 0; i < d; ++i) {
            const float qq = qs[i]*wk_scale;
            const char * wr = wk_base + i*wk_nb1;
            ae += qq*kvbits_load_weight<wt>(wr + b*wk_nb0);
            ao += qq*kvbits_load_weight<wt>(wr + (half + b)*wk_nb0);
        }
        qhp[h*half + b] = make_float2(2.0f*ae, 2.0f*ao);
        qspart += ae + ao;
    }

    float ckpart = 0.0f;
    for (int i = tid; i < d; i += KVBITS_NT) {
        ckpart += qs[i]*ck_eff[i];
    }

    red[tid] = qspart;
    __syncthreads();
    for (int off = KVBITS_NT/2; off > 0; off >>= 1) {
        if (tid < off) {
            red[tid] += red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        qsum_s = red[0];
    }
    __syncthreads();

    red[tid] = ckpart;
    __syncthreads();
    for (int off = KVBITS_NT/2; off > 0; off >>= 1) {
        if (tid < off) {
            red[tid] += red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        bias[h] = red[0] - 15.0f*qsum_s;
    }

    const float scalek = scale2*k_scale;
    for (int row = tid; row < n_kv; row += KVBITS_NT) {
        float mv = 0.0f;
        if (mask != nullptr) {
            const char * mp = mask + row*mask_nb0 + token*mask_nb1;
            mv = mask_f16 ? __half2float(*(const kvbits_half_t *) mp) : *(const float *) mp;
        }

        float score = -INFINITY;
        if (mv != -INFINITY) {
            const float * kr = kex + (((int64_t) stream*n_head_kv + hk)*n_kv + row)*d;
            float qk = 0.0f;
            for (int i = 0; i < d; ++i) {
                qk += qs[i]*kr[i];
            }
            score = scalek*qk + log2e*mv;
        }
        scores[h*row_stride + n_coded + row] = score;
    }
}

// Score packed coded rows once per KV-head group. Each warp owns pairs of
// token rows and lanes split the packed-byte dimension.
template<int G>
static __global__ void kvbits_score_coded_kernel(
        const uint8_t * __restrict__ codes,
        const size_t codes_nb1,
        const int32_t * __restrict__ meta,
        const size_t meta_nb0,
        const size_t meta_nb1,
        const int32_t * __restrict__ byte_idx,
        const size_t byte_idx_nb0,
        const float2 * __restrict__ qhp,
        const float * __restrict__ bias,
        float * __restrict__ scores,
        const int token,
        const int half,
        const int gqa,
        const int64_t row_stride,
        const int nsplit) {
    const int kvh   = blockIdx.x;
    const int split = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    int meta_col, stream, n_coded;
    kvbits_read_meta(meta, meta_nb0, meta_nb1, token, meta_col, stream, n_coded);

    extern __shared__ float smem[];
    float2  * qps   = (float2 *) smem;
    int32_t * bidxs = (int32_t *) (qps + G*half);

    const float2 * qsrc = qhp + kvh*gqa*half;
    for (int i = tid; i < gqa*half; i += KVBITS_NT) {
        qps[i] = qsrc[i];
    }
    for (int i = tid; i < half; i += KVBITS_NT) {
        bidxs[i] = kvbits_byte_idx_at(byte_idx, i, byte_idx_nb0);
    }
    __syncthreads();

    const int chunk  = (n_coded + nsplit - 1)/nsplit;
    const int tstart = split*chunk;
    const int tend   = min(n_coded, tstart + chunk);
    const int nchunk = (half + 31)/32;

    constexpr int NV = 2;
    constexpr int TSTEP = 8*NV;

    for (int t = tstart + warp; t < tend; t += TSTEP) {
        int rows[NV];
#pragma unroll
        for (int tv = 0; tv < NV; ++tv) {
            const int tt = t + 8*tv;
            rows[tv] = tt < tend ? kvbits_meta_at(meta, 2 + tt, meta_col, meta_nb0, meta_nb1) : -1;
        }

        float acc[NV][G];
#pragma unroll
        for (int tv = 0; tv < NV; ++tv) {
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                acc[tv][hh] = 0.0f;
            }
        }

#pragma unroll 4
        for (int c = 0; c < nchunk; ++c) {
            const int b = c*32 + lane;
            if (b >= half) {
                continue;
            }
            const int bi = bidxs[b];

            float lo[NV], hi[NV];
#pragma unroll
            for (int tv = 0; tv < NV; ++tv) {
                uint8_t byte = 0;
                if (rows[tv] >= 0) {
                    byte = __ldg(codes + (int64_t) rows[tv]*codes_nb1 + bi);
                }
                lo[tv] = (float) (byte & 15);
                hi[tv] = (float) (byte >> 4);
            }

#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                if (hh >= gqa) {
                    break;
                }
                const float2 qv = qps[hh*half + b];
#pragma unroll
                for (int tv = 0; tv < NV; ++tv) {
                    acc[tv][hh] = fmaf(qv.x, lo[tv], acc[tv][hh]);
                    acc[tv][hh] = fmaf(qv.y, hi[tv], acc[tv][hh]);
                }
            }
        }

#pragma unroll
        for (int tv = 0; tv < NV; ++tv) {
            const int tt = t + 8*tv;
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                if (hh >= gqa) {
                    break;
                }
                float sc = acc[tv][hh];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sc += __shfl_xor_sync(0xffffffffu, sc, off);
                }
                if (lane == 0 && tt < tend) {
                    const int h = kvh*gqa + hh;
                    scores[h*row_stride + tt] = sc + bias[h];
                }
            }
        }
    }
}

// Normalize one concatenated coded+exact score row in-place and record the
// coded probability mass used by the value algebra.
static __global__ void kvbits_softmax_kernel(
        float * __restrict__ scores,
        float * __restrict__ cmass,
        const int32_t * __restrict__ meta,
        const size_t meta_nb0,
        const size_t meta_nb1,
        const int token,
        const int n_kv,
        const int64_t row_stride) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x;

    int meta_col, stream, n_coded;
    kvbits_read_meta(meta, meta_nb0, meta_nb1, token, meta_col, stream, n_coded);

    const int len = n_coded + n_kv;
    float * row = scores + h*row_stride;

    __shared__ float red[KVBITS_NT];
    __shared__ float mx, invsum;

    float m = -INFINITY;
    float sm = 0.0f;
    for (int i = tid; i < len; i += KVBITS_NT) {
        const float x = row[i];
        if (x > m) {
            sm = (m == -INFINITY ? 0.0f : sm*exp2f(m - x)) + 1.0f;
            m = x;
        } else if (m != -INFINITY) {
            sm += exp2f(x - m);
        }
    }

    red[tid] = m;
    __syncthreads();
    for (int off = KVBITS_NT/2; off > 0; off >>= 1) {
        if (tid < off) {
            red[tid] = fmaxf(red[tid], red[tid + off]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        mx = red[0];
    }
    __syncthreads();
    const float mf = mx;

    if (mf == -INFINITY) {
        for (int i = tid; i < len; i += KVBITS_NT) {
            row[i] = 0.0f;
        }
        if (tid == 0) {
            cmass[h] = 0.0f;
        }
        return;
    }

    red[tid] = (m == -INFINITY) ? 0.0f : sm*exp2f(m - mf);
    __syncthreads();
    for (int off = KVBITS_NT/2; off > 0; off >>= 1) {
        if (tid < off) {
            red[tid] += red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        invsum = 1.0f/red[0];
    }
    __syncthreads();
    const float inv = invsum;

    float cm = 0.0f;
    for (int i = tid; i < len; i += KVBITS_NT) {
        const float pv = exp2f(row[i] - mf)*inv;
        row[i] = pv;
        if (i < n_coded) {
            cm += pv;
        }
    }

    red[tid] = cm;
    __syncthreads();
    for (int off = KVBITS_NT/2; off > 0; off >>= 1) {
        if (tid < off) {
            red[tid] += red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        cmass[h] = red[0];
    }
}

// Accumulate raw nibble moments for one token split. The output kernel
// reconstructs z = 2*x - 15 using the coded mass.
template<int G, int CMAX>
static __global__ void kvbits_accum_coded_kernel(
        const uint8_t * __restrict__ codes,
        const size_t codes_nb1,
        const float * __restrict__ probs,
        const int32_t * __restrict__ meta,
        const size_t meta_nb0,
        const size_t meta_nb1,
        const int32_t * __restrict__ byte_idx,
        const size_t byte_idx_nb0,
        float * __restrict__ part_u,
        const int token,
        const int half,
        const int r_layer,
        const int gqa,
        const int n_head,
        const int64_t row_stride,
        const int nsplit) {
    constexpr int TILE = 128;

    const int kvh   = blockIdx.x;
    const int split = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int nwarp = blockDim.x >> 5;

    int meta_col, stream, n_coded;
    kvbits_read_meta(meta, meta_nb0, meta_nb1, token, meta_col, stream, n_coded);

    const int chunk  = (n_coded + nsplit - 1)/nsplit;
    const int tstart = split*chunk;
    const int tend   = min(n_coded, tstart + chunk);
    const int nchunk = (half + 31)/32;

    __shared__ float ps[TILE*KVBITS_MAXG];
    __shared__ int32_t rows[TILE];
    __shared__ int32_t bidxs[KVBITS_MAX_HALF];

    for (int i = tid; i < half; i += blockDim.x) {
        bidxs[i] = kvbits_byte_idx_at(byte_idx, i, byte_idx_nb0);
    }
    __syncthreads();

    float ue[CMAX][G], uo[CMAX][G];
#pragma unroll
    for (int c = 0; c < CMAX; ++c) {
#pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            ue[c][hh] = 0.0f;
            uo[c][hh] = 0.0f;
        }
    }

    for (int base = tstart; base < tend; base += TILE) {
        const int tw = min(TILE, tend - base);

        for (int idx = tid; idx < TILE; idx += blockDim.x) {
            const int t = base + idx;
            rows[idx] = idx < tw ? kvbits_meta_at(meta, 2 + t, meta_col, meta_nb0, meta_nb1) : -1;
        }
        for (int idx = tid; idx < gqa*TILE; idx += blockDim.x) {
            const int hh = idx/TILE;
            const int ti = idx - hh*TILE;
            const int t  = base + ti;
            ps[idx] = ti < tw ? probs[(kvh*gqa + hh)*row_stride + t] : 0.0f;
        }
        __syncthreads();

        for (int ti = 0; ti < tw; ++ti) {
            float p[G];
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                p[hh] = hh < gqa ? ps[hh*TILE + ti] : 0.0f;
            }

            const uint8_t * row = codes + (int64_t) rows[ti]*codes_nb1;

#pragma unroll
            for (int cj = 0; cj < CMAX; ++cj) {
                const int c = warp + nwarp*cj;
                if (c < nchunk) {
                    const int b = c*32 + lane;
                    if (b < half) {
                        const uint8_t byte = __ldg(row + bidxs[b]);
                        const float lo = (float) (byte & 15);
                        const float hi = (float) (byte >> 4);
#pragma unroll
                        for (int hh = 0; hh < G; ++hh) {
                            if (hh >= gqa) {
                                break;
                            }
                            ue[cj][hh] = fmaf(p[hh], lo, ue[cj][hh]);
                            uo[cj][hh] = fmaf(p[hh], hi, uo[cj][hh]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int cj = 0; cj < CMAX; ++cj) {
        const int c = warp + nwarp*cj;
        if (c < nchunk) {
            const int b = c*32 + lane;
            if (b < half) {
#pragma unroll
                for (int hh = 0; hh < G; ++hh) {
                    if (hh >= gqa) {
                        break;
                    }
                    const int h = kvh*gqa + hh;
                    float * dst = part_u + ((int64_t) split*n_head + h)*r_layer;
                    dst[b]        = ue[cj][hh];
                    dst[half + b] = uo[cj][hh];
                }
            }
        }
    }
}

// Sum split partials, apply W_V, and add the exact-cache output.
template<ggml_type wt>
static __global__ void kvbits_output_kernel(
        const float * __restrict__ part_u,
        const float * __restrict__ probs,
        const float * __restrict__ cmass,
        const float * __restrict__ vex,
        const char * __restrict__ wv,
        const float * __restrict__ cparams,
        const int32_t * __restrict__ meta,
        const size_t meta_nb0,
        const size_t meta_nb1,
        float * __restrict__ out,
        const int token,
        const int d,
        const int r_layer,
        const int gqa,
        const int n_head,
        const int n_head_kv,
        const int n_kv,
        const int64_t row_stride,
        const int nsplit,
        const size_t wv_nb0,
        const size_t wv_nb1,
        const size_t wv_nb2,
        const size_t out_nb0,
        const size_t out_nb1,
        const size_t out_nb2) {
    const int h   = blockIdx.x;
    const int hk  = h/gqa;
    const int tid = threadIdx.x;

    int meta_col, stream, n_coded;
    kvbits_read_meta(meta, meta_nb0, meta_nb1, token, meta_col, stream, n_coded);

    __shared__ float us[KVBITS_MAX_R];
    __shared__ float pex[KVBITS_MAX_NE];
    __shared__ float red[KVBITS_NT];

    const float cm = cmass[h];
    for (int r = tid; r < r_layer; r += KVBITS_NT) {
        float raw = 0.0f;
        for (int sp = 0; sp < nsplit; ++sp) {
            raw += part_u[((int64_t) sp*n_head + h)*r_layer + r];
        }
        us[r] = 2.0f*raw - 15.0f*cm;
    }
    for (int row = tid; row < n_kv; row += KVBITS_NT) {
        pex[row] = probs[h*row_stride + n_coded + row];
    }
    __syncthreads();

    const bool split2 = d <= KVBITS_NT/2;
    const int k2 = split2 ? tid/d : 0;
    const int i  = split2 ? tid%d : tid;
    const bool active = split2 ? tid < 2*d : tid < d;

    float acc = 0.0f;
    if (active) {
        const char * wv_base = wv + i*wv_nb0 + hk*wv_nb2;
        const int rstep = split2 ? 2 : 1;
#pragma unroll 8
        for (int r = k2; r < r_layer; r += rstep) {
            acc += us[r]*kvbits_load_weight<wt>(wv_base + r*wv_nb1);
        }
    }
    red[tid] = acc;
    __syncthreads();

    if (tid < d) {
        const float oc_acc = split2 ? red[tid] + red[tid + d] : red[tid];

        const int64_t np_head = 2*n_head_kv;
        const int64_t np_cv   = np_head + 2 + n_head_kv*d;
        const float wv_scale = cparams[n_head_kv + hk];
        const float v_scale  = cparams[2*n_head_kv + 1];
        const float * cv     = cparams + np_cv + hk*d;

        float oe = 0.0f;
        const float * vx = vex + ((int64_t) stream*n_head_kv + hk)*n_kv*d + tid;
        for (int row = 0; row < n_kv; ++row) {
            oe += pex[row]*v_scale*vx[row*d];
        }

        float * op = (float *) ((char *) out + tid*out_nb0 + h*out_nb1 + token*out_nb2);
        *op = oc_acc*wv_scale + cm*cv[tid] + oe;
    }
}

static int kvbits_nsplit(int n_head_kv, int64_t n_coded_max) {
    const int target_blocks = n_head_kv >= 4 ? 512 : 256;
    const int want = std::max(1, target_blocks/n_head_kv);
    const int cap  = std::max<int64_t>(1, (n_coded_max + 127)/128);
    return std::min<int64_t>(want, cap);
}

static bool kvbits_gqa_supported(int64_t gqa) {
    return gqa == 1 || gqa == 2 || gqa == 4 || gqa == 8 || gqa == 16;
}

static bool kvbits_exact_tensor_supported(const ggml_tensor * t) {
    if (ggml_get_to_fp32_nc_cuda(t->type) == nullptr) {
        return false;
    }
    if (t->nb[0] != ggml_type_size(t->type) || t->ne[0] % ggml_blck_size(t->type) != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (t->nb[i] % ggml_type_size(t->type) != 0) {
            return false;
        }
    }
    return true;
}

template<int G>
static void kvbits_launch_score(
        dim3 grid, size_t shmem, cudaStream_t stream,
        const uint8_t * codes, size_t codes_nb1,
        const int32_t * meta, size_t meta_nb0, size_t meta_nb1,
        const int32_t * byte_idx, size_t byte_idx_nb0,
        const float2 * qhp, const float * bias, float * scores,
        int token, int half, int gqa, int64_t row_stride, int nsplit) {
    kvbits_score_coded_kernel<G><<<grid, KVBITS_NT, shmem, stream>>>(
        codes, codes_nb1, meta, meta_nb0, meta_nb1, byte_idx, byte_idx_nb0,
        qhp, bias, scores, token, half, gqa, row_stride, nsplit);
}

template<int G>
static void kvbits_launch_accum_cmax(
        int cmax, dim3 grid, int nthreads, cudaStream_t stream,
        const uint8_t * codes, size_t codes_nb1,
        const float * probs,
        const int32_t * meta, size_t meta_nb0, size_t meta_nb1,
        const int32_t * byte_idx, size_t byte_idx_nb0,
        float * part_u,
        int token, int half, int r_layer, int gqa, int n_head, int64_t row_stride, int nsplit) {
    if (cmax == 1) {
        kvbits_accum_coded_kernel<G, 1><<<grid, nthreads, 0, stream>>>(
            codes, codes_nb1, probs, meta, meta_nb0, meta_nb1, byte_idx, byte_idx_nb0,
            part_u, token, half, r_layer, gqa, n_head, row_stride, nsplit);
    } else if (cmax == 2) {
        kvbits_accum_coded_kernel<G, 2><<<grid, nthreads, 0, stream>>>(
            codes, codes_nb1, probs, meta, meta_nb0, meta_nb1, byte_idx, byte_idx_nb0,
            part_u, token, half, r_layer, gqa, n_head, row_stride, nsplit);
    } else {
        GGML_ASSERT(cmax == 3);
        kvbits_accum_coded_kernel<G, 3><<<grid, nthreads, 0, stream>>>(
            codes, codes_nb1, probs, meta, meta_nb0, meta_nb1, byte_idx, byte_idx_nb0,
            part_u, token, half, r_layer, gqa, n_head, row_stride, nsplit);
    }
}

template<int G>
static void kvbits_launch_accum(
        int cmax, dim3 grid, int nthreads, cudaStream_t stream,
        const uint8_t * codes, size_t codes_nb1,
        const float * probs,
        const int32_t * meta, size_t meta_nb0, size_t meta_nb1,
        const int32_t * byte_idx, size_t byte_idx_nb0,
        float * part_u,
        int token, int half, int r_layer, int gqa, int n_head, int64_t row_stride, int nsplit) {
    kvbits_launch_accum_cmax<G>(cmax, grid, nthreads, stream,
        codes, codes_nb1, probs, meta, meta_nb0, meta_nb1, byte_idx, byte_idx_nb0,
        part_u, token, half, r_layer, gqa, n_head, row_stride, nsplit);
}

#define KVBITS_DISPATCH_GQA(gqa, call) \
    do { \
        switch (gqa) { \
            case 1:  { constexpr int G = 1;  call; } break; \
            case 2:  { constexpr int G = 2;  call; } break; \
            case 4:  { constexpr int G = 4;  call; } break; \
            case 8:  { constexpr int G = 8;  call; } break; \
            case 16: { constexpr int G = 16; call; } break; \
            default: GGML_ABORT("unsupported kvbits GQA size"); \
        } \
    } while (0)

void ggml_cuda_attn_kvbits(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * codes     = dst->src[4];
    const ggml_tensor * code_meta = dst->src[5];
    const ggml_tensor * wk        = dst->src[6];
    const ggml_tensor * wv        = dst->src[7];
    const ggml_tensor * cparams   = dst->src[8];
    const ggml_tensor * byte_idx  = dst->src[9];

    GGML_ASSERT(ggml_cuda_attn_kvbits_supported(ctx.device, dst));

    const int64_t d         = q->ne[0];
    const int64_t n_token   = q->ne[1];
    const int64_t n_head    = q->ne[2];
    const int64_t n_head_kv = k->ne[2];
    const int64_t n_kv      = k->ne[1];
    const int64_t n_stream  = k->ne[3];
    const int64_t r_layer   = wk->ne[0];
    const int64_t half      = r_layer/2;
    const int64_t gqa       = n_head/n_head_kv;
    const int64_t max_coded = code_meta->ne[0] - 2;
    const int64_t row_stride = max_coded + n_kv;
    const int nsplit = kvbits_nsplit((int) n_head_kv, max_coded);

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float> kex(ctx.pool());
    ggml_cuda_pool_alloc<float> vex(ctx.pool());
    const int64_t n_exact = n_stream*n_head_kv*n_kv*d;
    kex.alloc(n_exact);
    vex.alloc(n_exact);

    for (const ggml_tensor * t : {k, v}) {
        const to_fp32_nc_cuda_t convert = ggml_get_to_fp32_nc_cuda(t->type);
        GGML_ASSERT(convert != nullptr);
        const int64_t ts = ggml_type_size(t->type);
        float * out = t == k ? kex.get() : vex.get();
        convert(t->data, out,
            t->ne[0], t->ne[1], t->ne[2], t->ne[3],
            t->nb[1]/ts, t->nb[2]/ts, t->nb[3]/ts, stream);
    }

    ggml_cuda_pool_alloc<float2> qhp(ctx.pool(), n_head*half);
    ggml_cuda_pool_alloc<float>  bias(ctx.pool(), n_head);
    ggml_cuda_pool_alloc<float>  scores(ctx.pool(), n_head*row_stride);
    ggml_cuda_pool_alloc<float>  cmass(ctx.pool(), n_head);
    ggml_cuda_pool_alloc<float>  part_u(ctx.pool(), (int64_t) nsplit*n_head*r_layer);

    const float scale2 = 1.4426950408889634f/sqrtf((float) d);
    const float log2e  = 1.4426950408889634f;

    const size_t score_shmem = (size_t) gqa*half*sizeof(float2) + half*sizeof(int32_t);
    const dim3 score_grid((unsigned) n_head_kv, (unsigned) nsplit);

    const int nchunk = (int) ((half + 31)/32);
    const int nwpass = std::max(1, std::min(8, nchunk));
    const int cmax   = (nchunk + nwpass - 1)/nwpass;
    const int accum_threads = nwpass*32;
    GGML_ASSERT(cmax <= 3);

    for (int64_t token64 = 0; token64 < n_token; ++token64) {
        const int token = (int) token64;

        if (wk->type == GGML_TYPE_F16) {
            kvbits_fold_kernel<GGML_TYPE_F16><<<n_head, KVBITS_NT, 0, stream>>>(
                (const float *) q->data, kex.get(), (const char *) wk->data, (const float *) cparams->data,
                (const char *) (mask ? mask->data : nullptr), mask && mask->type == GGML_TYPE_F16,
                (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                qhp.get(), bias.get(), scores.get(), token,
                (int) d, (int) r_layer, (int) half, (int) gqa, (int) n_head_kv, (int) n_kv, row_stride,
                q->nb[1], q->nb[2], wk->nb[0], wk->nb[1], wk->nb[2],
                mask ? mask->nb[0] : 0, mask ? mask->nb[1] : 0, scale2, log2e);
        } else {
            kvbits_fold_kernel<GGML_TYPE_F32><<<n_head, KVBITS_NT, 0, stream>>>(
                (const float *) q->data, kex.get(), (const char *) wk->data, (const float *) cparams->data,
                (const char *) (mask ? mask->data : nullptr), mask && mask->type == GGML_TYPE_F16,
                (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                qhp.get(), bias.get(), scores.get(), token,
                (int) d, (int) r_layer, (int) half, (int) gqa, (int) n_head_kv, (int) n_kv, row_stride,
                q->nb[1], q->nb[2], wk->nb[0], wk->nb[1], wk->nb[2],
                mask ? mask->nb[0] : 0, mask ? mask->nb[1] : 0, scale2, log2e);
        }

        switch (gqa) {
            case 1:
                kvbits_launch_score<1>(score_grid, score_shmem, stream,
                    (const uint8_t *) codes->data, codes->nb[1],
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], qhp.get(), bias.get(), scores.get(),
                    token, (int) half, (int) gqa, row_stride, nsplit);
                break;
            case 2:
                kvbits_launch_score<2>(score_grid, score_shmem, stream,
                    (const uint8_t *) codes->data, codes->nb[1],
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], qhp.get(), bias.get(), scores.get(),
                    token, (int) half, (int) gqa, row_stride, nsplit);
                break;
            case 4:
                kvbits_launch_score<4>(score_grid, score_shmem, stream,
                    (const uint8_t *) codes->data, codes->nb[1],
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], qhp.get(), bias.get(), scores.get(),
                    token, (int) half, (int) gqa, row_stride, nsplit);
                break;
            case 8:
                kvbits_launch_score<8>(score_grid, score_shmem, stream,
                    (const uint8_t *) codes->data, codes->nb[1],
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], qhp.get(), bias.get(), scores.get(),
                    token, (int) half, (int) gqa, row_stride, nsplit);
                break;
            case 16:
                kvbits_launch_score<16>(score_grid, score_shmem, stream,
                    (const uint8_t *) codes->data, codes->nb[1],
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], qhp.get(), bias.get(), scores.get(),
                    token, (int) half, (int) gqa, row_stride, nsplit);
                break;
            default:
                GGML_ABORT("unsupported kvbits GQA size");
        }

        kvbits_softmax_kernel<<<n_head, KVBITS_NT, 0, stream>>>(
            scores.get(), cmass.get(), (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
            token, (int) n_kv, row_stride);

        const dim3 accum_grid((unsigned) n_head_kv, (unsigned) nsplit);
        switch (gqa) {
            case 1:
                kvbits_launch_accum<1>(cmax, accum_grid, accum_threads, stream,
                    (const uint8_t *) codes->data, codes->nb[1], scores.get(),
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], part_u.get(),
                    token, (int) half, (int) r_layer, (int) gqa, (int) n_head, row_stride, nsplit);
                break;
            case 2:
                kvbits_launch_accum<2>(cmax, accum_grid, accum_threads, stream,
                    (const uint8_t *) codes->data, codes->nb[1], scores.get(),
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], part_u.get(),
                    token, (int) half, (int) r_layer, (int) gqa, (int) n_head, row_stride, nsplit);
                break;
            case 4:
                kvbits_launch_accum<4>(cmax, accum_grid, accum_threads, stream,
                    (const uint8_t *) codes->data, codes->nb[1], scores.get(),
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], part_u.get(),
                    token, (int) half, (int) r_layer, (int) gqa, (int) n_head, row_stride, nsplit);
                break;
            case 8:
                kvbits_launch_accum<8>(cmax, accum_grid, accum_threads, stream,
                    (const uint8_t *) codes->data, codes->nb[1], scores.get(),
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], part_u.get(),
                    token, (int) half, (int) r_layer, (int) gqa, (int) n_head, row_stride, nsplit);
                break;
            case 16:
                kvbits_launch_accum<16>(cmax, accum_grid, accum_threads, stream,
                    (const uint8_t *) codes->data, codes->nb[1], scores.get(),
                    (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                    (const int32_t *) byte_idx->data, byte_idx->nb[0], part_u.get(),
                    token, (int) half, (int) r_layer, (int) gqa, (int) n_head, row_stride, nsplit);
                break;
            default:
                GGML_ABORT("unsupported kvbits GQA size");
        }

        if (wv->type == GGML_TYPE_F16) {
            kvbits_output_kernel<GGML_TYPE_F16><<<n_head, KVBITS_NT, 0, stream>>>(
                part_u.get(), scores.get(), cmass.get(), vex.get(), (const char *) wv->data, (const float *) cparams->data,
                (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                (float *) dst->data, token,
                (int) d, (int) r_layer, (int) gqa, (int) n_head, (int) n_head_kv, (int) n_kv,
                row_stride, nsplit, wv->nb[0], wv->nb[1], wv->nb[2], dst->nb[0], dst->nb[1], dst->nb[2]);
        } else {
            kvbits_output_kernel<GGML_TYPE_F32><<<n_head, KVBITS_NT, 0, stream>>>(
                part_u.get(), scores.get(), cmass.get(), vex.get(), (const char *) wv->data, (const float *) cparams->data,
                (const int32_t *) code_meta->data, code_meta->nb[0], code_meta->nb[1],
                (float *) dst->data, token,
                (int) d, (int) r_layer, (int) gqa, (int) n_head, (int) n_head_kv, (int) n_kv,
                row_stride, nsplit, wv->nb[0], wv->nb[1], wv->nb[2], dst->nb[0], dst->nb[1], dst->nb[2]);
        }
    }
}

bool ggml_cuda_attn_kvbits_supported(int device, const ggml_tensor * dst) {
    if (getenv("GGML_CUDA_DISABLE_ATTN_KVBITS") != nullptr) {
        return false;
    }

    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * codes     = dst->src[4];
    const ggml_tensor * code_meta = dst->src[5];
    const ggml_tensor * wk        = dst->src[6];
    const ggml_tensor * wv        = dst->src[7];
    const ggml_tensor * cparams   = dst->src[8];
    const ggml_tensor * byte_idx  = dst->src[9];

    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        q->type != GGML_TYPE_F32 || q->ne[3] != 1 || q->nb[0] != sizeof(float) ||
        codes->type != GGML_TYPE_I8 || !ggml_is_contiguous(codes) ||
        code_meta->type != GGML_TYPE_I32 || code_meta->ne[0] < 2 || code_meta->ne[1] < 2 ||
        cparams->type != GGML_TYPE_F32 || !ggml_is_contiguous(cparams) ||
        byte_idx->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t d         = q->ne[0];
    const int64_t n_head    = q->ne[2];
    const int64_t n_head_kv = k->ne[2];
    const int64_t n_kv      = k->ne[1];
    const int64_t r_layer   = wk->ne[0];
    const int64_t half      = r_layer/2;

    if (d <= 0 || d > KVBITS_MAX_D || n_kv <= 0 || n_kv > KVBITS_MAX_NE ||
        r_layer <= 0 || r_layer%2 != 0 || r_layer > KVBITS_MAX_R ||
        n_head <= 0 || n_head_kv <= 0 || n_head%n_head_kv != 0) {
        return false;
    }

    const int64_t gqa = n_head/n_head_kv;
    if (!kvbits_gqa_supported(gqa)) {
        return false;
    }

    if ((wk->type != GGML_TYPE_F16 && wk->type != GGML_TYPE_F32) ||
        (wv->type != GGML_TYPE_F16 && wv->type != GGML_TYPE_F32)) {
        return false;
    }

    if (!kvbits_exact_tensor_supported(k) || !kvbits_exact_tensor_supported(v)) {
        return false;
    }

    if (mask && ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) ||
            mask->nb[0] != ggml_type_size(mask->type))) {
        return false;
    }

    if (byte_idx->ne[0] < half || cparams->ne[0] < 2*n_head_kv + 2 + 2*n_head_kv*d) {
        return false;
    }

    const int nchunk = (int) ((half + 31)/32);
    const int nwpass = std::max(1, std::min(8, nchunk));
    const int cmax   = (nchunk + nwpass - 1)/nwpass;
    if (cmax > 3) {
        return false;
    }

    const size_t score_shmem = (size_t) gqa*half*sizeof(float2) + half*sizeof(int32_t);
    if (score_shmem > ggml_cuda_info().devices[device].smpb) {
        return false;
    }

    return true;
}
