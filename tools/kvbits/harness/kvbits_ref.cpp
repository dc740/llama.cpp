// kvbits_ref.cpp — CPU reference implementation of DECODE-SPEC.md.
// The executable spec: plain fp32, naive GEMMs, clarity over speed.
// Optimization is phase 4; this file is what kernels are validated against.
#include "kvbits_ref.h"
#include <cmath>
#include <vector>
#include <cstring>

static constexpr float LOG2E = 1.4426950408889634f;

// layer byte-slice extraction per spec: global [0:g2] + band [s2:s2+b2] cyclic-wrap
std::vector<uint8_t> layer_slice(const uint8_t* zp, int n, int stride, int g2, int s2, int r_layer) {
    int b2 = r_layer / 2 - g2;
    std::vector<uint8_t> out(n * (g2 + b2));
    for (int t = 0; t < n; t++) {
        const uint8_t* row = zp + (size_t)t * stride;
        uint8_t* dst = out.data() + (size_t)t * (g2 + b2);
        memcpy(dst, row, g2);
        if (s2 + b2 <= stride) {
            memcpy(dst + g2, row + s2, b2);
        } else {
            int first = stride - s2;
            memcpy(dst + g2, row + s2, first);
            memcpy(dst + g2 + first, row + g2, b2 - first);
        }
    }
    return out;
}

// unpack [n, r_layer/2] bytes -> z_ord [n, r_layer] fp32, [all evens | all odds], *2-15
static void unpack_zord(const uint8_t* zsl, int n, int r_layer, float* z_ord) {
    int half = r_layer / 2;
    for (int t = 0; t < n; t++) {
        const uint8_t* row = zsl + (size_t)t * half;
        float* ev = z_ord + (size_t)t * r_layer;
        float* od = ev + half;
        for (int i = 0; i < half; i++) {
            ev[i] = (float)((row[i] & 15) * 2 - 15);
            od[i] = (float)((row[i] >> 4) * 2 - 15);
        }
    }
}

// full decode step per DECODE-SPEC.md. All inputs fp32 row-major.
// q [H_q,d], zp packed [n,stride], kx/vx [H_kv,n_e,d], rope_m [n,H_kv,d].
// codec: WK [H_kv,d,r_layer], WV [H_kv,r_layer,d], sK/sV [H_kv], cK_f/cV_f/mu [H_kv,d]
void kvbits_decode_ref(const DecodeParams& p, const float* q, const uint8_t* zp,
                       const float* kx, const float* vx, const float* rope_m,
                       float* out) {
    int H_q = p.H_q, H_kv = p.H_kv, d = p.d, r_layer = p.r_layer;
    int g = H_q / H_kv, n = p.n_coded, n_e = p.n_exact;
    float scale = LOG2E / sqrtf((float)d);

    // 1. extract + unpack codes
    std::vector<uint8_t> zsl = layer_slice(zp, n, p.stride, p.g2, p.s2, r_layer);
    std::vector<float> z_ord((size_t)n * r_layer);
    unpack_zord(zsl.data(), n, r_layer, z_ord.data());

    // 2. fold queries into code space: qh[h] = (q[h]*sK[kvh]) @ WK[kvh]
    std::vector<float> qh((size_t)H_q * r_layer, 0.0f);
    for (int h = 0; h < H_q; h++) {
        int hk = h / g;
        float sk = p.sK[hk];
        const float* WK = p.WK + (size_t)hk * d * r_layer;
        for (int r = 0; r < r_layer; r++) {
            float acc = 0.0f;
            for (int i = 0; i < d; i++) acc += q[h * d + i] * sk * WK[(size_t)i * r_layer + r];
            qh[(size_t)h * r_layer + r] = acc;
        }
    }

    // 3. coded scores + offsets + rope correction
    std::vector<float> s_all((size_t)H_q * (n + n_e));
    for (int h = 0; h < H_q; h++) {
        int hk = h / g;
        float ck = 0.0f;
        for (int i = 0; i < d; i++) ck += q[h * d + i] * p.cK_f[hk * d + i];
        for (int t = 0; t < n; t++) {
            float acc = 0.0f;
            for (int r = 0; r < r_layer; r++)
                acc += qh[(size_t)h * r_layer + r] * z_ord[(size_t)t * r_layer + r];
            float rm = 0.0f;
            for (int i = 0; i < d; i++)
                rm += q[h * d + i] * scale * rope_m[((size_t)t * H_kv + hk) * d + i];
            s_all[(size_t)h * (n + n_e) + t] = acc + ck + rm;
        }
        // 4. exact scores
        for (int t = 0; t < n_e; t++) {
            float acc = 0.0f;
            for (int i = 0; i < d; i++)
                acc += q[h * d + i] * scale * kx[((size_t)hk * n_e + t) * d + i];
            s_all[(size_t)h * (n + n_e) + n + t] = acc;
        }
    }

    // 5. softmax in exp2 space over coded+exact
    std::vector<float> probs((size_t)H_q * (n + n_e));
    for (int h = 0; h < H_q; h++) {
        float* row = s_all.data() + (size_t)h * (n + n_e);
        float mx = row[0];
        for (int i = 1; i < n + n_e; i++) mx = row[i] > mx ? row[i] : mx;
        float sum = 0.0f;
        for (int i = 0; i < n + n_e; i++) {
            float e = exp2f(row[i] - mx);
            row[i] = e; sum += e;
        }
        for (int i = 0; i < n + n_e; i++) probs[(size_t)h * (n + n_e) + i] = row[i] / sum;
    }

    // 6. u[h] = sum_t p_c * z_ord  and coded mass
    std::vector<float> u((size_t)H_q * r_layer, 0.0f);
    std::vector<float> cmass(H_q, 0.0f);
    for (int h = 0; h < H_q; h++) {
        const float* pc = probs.data() + (size_t)h * (n + n_e);
        for (int t = 0; t < n; t++) {
            float w = pc[t];
            cmass[h] += w;
            for (int r = 0; r < r_layer; r++)
                u[(size_t)h * r_layer + r] += w * z_ord[(size_t)t * r_layer + r];
        }
    }

    // 7. coded output: (u @ WV) * sV + mass*cV_f ; 8. exact output; 9. sum
    for (int h = 0; h < H_q; h++) {
        int hk = h / g;
        const float* WV = p.WV + (size_t)hk * r_layer * d;
        for (int i = 0; i < d; i++) {
            float acc = 0.0f;
            for (int r = 0; r < r_layer; r++)
                acc += u[(size_t)h * r_layer + r] * WV[(size_t)r * d + i];
            acc *= p.sV[hk];
            acc += cmass[h] * p.cV_f[hk * d + i];
            float oe = 0.0f;
            const float* pe = probs.data() + (size_t)h * (n + n_e) + n;
            for (int t = 0; t < n_e; t++)
                oe += pe[t] * vx[((size_t)hk * n_e + t) * d + i];
            out[h * d + i] = acc + oe;
        }
    }
}
