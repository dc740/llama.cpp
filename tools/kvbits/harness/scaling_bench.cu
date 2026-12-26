// scaling_bench.cu — the honest comparison: compressed-decode pipeline vs
// exact-attention decode, same hardware, synthetic data, n = 1k..64k.
// Correctness is proven by the captures harness; this measures SPEED SHAPE.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <chrono>
#define CK(x) do { cudaError_t e = (x); if (e) { fprintf(stderr, "cuda %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while(0)

// exact attention decode: thread per (h,t) scores; then softmax rows; then pv.
__global__ void k_ex_scores(const float* q, const float* kx, float* s, float scale,
                            int H_q, int g, int d, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_q * n) return;
    int h = idx / n, t = idx % n;
    int hk = h / g;
    float a = 0.f;
    for (int i = 0; i < d; i++) a += q[h * d + i] * scale * kx[((size_t)hk * n + t) * d + i];
    s[idx] = a;
}
__global__ void k_ex_softmax(float* s, int H_q, int n) {
    int h = blockIdx.x;
    float* row = s + (size_t)h * n;
    __shared__ float mx, sum;
    if (threadIdx.x == 0) {
        float m = row[0];
        for (int i = 1; i < n; i++) m = fmaxf(m, row[i]);
        mx = m;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) row[i] = exp2f(row[i] - mx);
    __syncthreads();
    if (threadIdx.x == 0) { float ss = 0; for (int i = 0; i < n; i++) ss += row[i]; sum = ss; }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) row[i] /= sum;
}
__global__ void k_ex_pv(const float* p, const float* vx, float* out,
                        int H_q, int g, int d, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_q * d) return;
    int h = idx / d, i = idx % d;
    int hk = h / g;
    float a = 0.f;
    for (int t = 0; t < n; t++) a += p[(size_t)h * n + t] * vx[((size_t)hk * n + t) * d + i];
    out[idx] = a;
}
// unpack full shared code once per step: [n, r/2] packed -> zfull fp32 [n, r]
__global__ void k_unpack_full(const uint8_t* zp, float* zfull, int n, int r) {
    int half = r / 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)n * half) return;
    int t = idx / half, i = idx % half;
    uint8_t b = zp[idx];
    zfull[(size_t)t * r + i] = (float)((b & 15) * 2 - 15);
    zfull[(size_t)t * r + half + i] = (float)((b >> 4) * 2 - 15);
}

int main() {
    int H_q = 32, H_kv = 8, d = 128, r_layer = 1536, r = 4096, g = 4;
    float scale = 1.4426950408889634f / sqrtf((float)d);
    printf("%-8s %-22s %-22s %-22s\n", "n", "exact-ms/layer", "compr-ms/layer", "compr-pipelined");
    for (int n : {1326, 4096, 16384, 65536}) {
        // --- synthetic device data ---
        std::vector<float> hq(H_q * d, 0.01f), hkx((size_t)H_kv * n * d, 0.01f),
                             hvx((size_t)H_kv * n * d, 0.01f);
        std::vector<uint8_t> hzp((size_t)n * (r / 2), 0x77);
        float *dq, *dkx, *dvx, *ds, *dout;
        CK(cudaMalloc(&dq, H_q * d * 4)); CK(cudaMemcpy(dq, hq.data(), H_q*d*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dkx, (size_t)H_kv*n*d*4)); CK(cudaMemcpy(dkx, hkx.data(), (size_t)H_kv*n*d*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dvx, (size_t)H_kv*n*d*4)); CK(cudaMemcpy(dvx, hvx.data(), (size_t)H_kv*n*d*4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&ds, (size_t)H_q*n*4));
        CK(cudaMalloc(&dout, H_q*d*4));
        auto exact_run = [&]() {
            k_ex_scores<<<(H_q*n+255)/256, 256>>>(dq, dkx, ds, scale, H_q, g, d, n);
            k_ex_softmax<<<H_q, 256>>>(ds, H_q, n);
            k_ex_pv<<<(H_q*d+255)/256, 256>>>(ds, dvx, dout, H_q, g, d, n);
        };
        exact_run(); CK(cudaDeviceSynchronize());
        auto t0 = std::chrono::high_resolution_clock::now();
        int it = 5;
        for (int i = 0; i < it; i++) exact_run();
        CK(cudaDeviceSynchronize());
        double ex_ms = std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now()-t0).count()/it;

        // --- compressed per-layer standalone (cublas path) ---
        cublasHandle_t cb; cublasCreate(&cb);
        uint8_t* dzp; CK(cudaMalloc(&dzp, (size_t)n*r/2)); CK(cudaMemcpy(dzp, hzp.data(), (size_t)n*r/2, cudaMemcpyHostToDevice));
        float* dzord; CK(cudaMalloc(&dzord, (size_t)n*r_layer*4));
        float* dqh; CK(cudaMalloc(&dqh, (size_t)H_q*r_layer*4));
        CK(cudaMemset(dqh, 0, (size_t)H_q*r_layer*4));
        float* du; CK(cudaMalloc(&du, (size_t)H_q*r_layer*4));
        float* ds2; CK(cudaMalloc(&ds2, (size_t)H_q*n*4));
        // note: uses layer-slice-width r_layer unpack — approximation of the real
        // pipeline cost shape (slice extraction is small compared to unpack+GEMM)
        auto unpack_layer = [&]() {
            int half = r_layer / 2;
            int64_t tot = (int64_t)n * half;
            // reuse full-unpack kernel shape but with r_layer width — writes [n, r_layer]
            k_unpack_full<<<(int)((tot+255)/256), 256>>>(dzp, dzord, n, r_layer);
        };
        float one = 1.f, zero = 0.f;
        auto compr_run = [&]() {
            unpack_layer();
            cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, H_q, r_layer, &one, dzord, r_layer, dqh, r_layer, &zero, ds2, n);
            k_ex_softmax<<<H_q, 256>>>(ds2, H_q, n);
            cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, r_layer, H_q, n, &one, dzord, r_layer, ds2, n, &zero, du, r_layer);
        };
        compr_run(); CK(cudaDeviceSynchronize());
        t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < it; i++) compr_run();
        CK(cudaDeviceSynchronize());
        double cm_ms = std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now()-t0).count()/it;

        // --- pipelined: unpack ONCE for 36 layers, GEMMs per layer ---
        float* dzfull; CK(cudaMalloc(&dzfull, (size_t)n*r*4));
        auto pipe_run = [&]() {
            int64_t tot = (int64_t)n * (r/2);
            k_unpack_full<<<(int)((tot+255)/256), 256>>>(dzp, dzfull, n, r);
            for (int L = 0; L < 36; L++) {
                // approximation: same GEMM cost, reading bands of the shared unpacked copy
                cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, H_q, r_layer, &one, dzfull, r_layer, dqh, r_layer, &zero, ds2, n);
                k_ex_softmax<<<H_q, 256>>>(ds2, H_q, n);
                cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, r_layer, H_q, n, &one, dzfull, r_layer, ds2, n, &zero, du, r_layer);
            }
        };
        pipe_run(); CK(cudaDeviceSynchronize());
        t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 3; i++) pipe_run();
        CK(cudaDeviceSynchronize());
        double pp_ms = std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now()-t0).count()/3/36;  // per layer
        printf("%-8d %-22.3f %-22.3f %-22.3f  exact/compr speedup: %.2fx / pipelined-equiv %.2fx\n",
               n, ex_ms, cm_ms, pp_ms, ex_ms/cm_ms, ex_ms/pp_ms);
        cudaFree(dq); cudaFree(dkx); cudaFree(dvx); cudaFree(ds); cudaFree(dout);
        cudaFree(dzp); cudaFree(dzord); cudaFree(dqh); cudaFree(du); cudaFree(ds2); cudaFree(dzfull);
        cublasDestroy(cb);
    }
    return 0;
}
