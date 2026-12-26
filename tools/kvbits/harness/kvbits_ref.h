#pragma once
#include <cstdint>
#include <vector>

struct DecodeParams {
    int H_q, H_kv, d, r_layer;
    int n_coded, n_exact, stride;
    int g2, s2;
    const float *WK, *WV, *sK, *sV, *cK_f, *cV_f, *mu;
};

void kvbits_decode_ref(const DecodeParams& p, const float* q, const uint8_t* zp,
                       const float* kx, const float* vx, const float* rope_m,
                       float* out);
std::vector<uint8_t> layer_slice(const uint8_t* zp, int n, int stride, int g2, int s2, int r_layer);
