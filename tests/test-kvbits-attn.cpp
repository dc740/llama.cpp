// test-kvbits-attn.cpp: validate the kvbits fused attention op against an independent scalar reference.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static constexpr float LOG2E = 1.4426950408889634f;

static ggml_backend_t g_backend = nullptr;

static float frand(uint64_t & state) {
    state = state*6364136223846793005ULL + 1442695040888963407ULL;
    return (float) ((state >> 33) & 0xffffff)/(float) 0x800000 - 1.0f;
}

template<typename T>
static bool load_raw(const std::string & path, std::vector<T> & data, size_t n_elem) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        printf("missing capture file: %s\n", path.c_str());
        return false;
    }

    data.resize(n_elem);
    in.read((char *) data.data(), n_elem*sizeof(T));

    if ((size_t) in.gcount() != n_elem*sizeof(T)) {
        printf("short capture file: %s\n", path.c_str());
        return false;
    }

    return true;
}

static float load_weight_ref(const ggml_tensor * t, int64_t i0, int64_t i1, int64_t i2) {
    const char * ptr = (const char *) t->data + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2];
    if (t->type == GGML_TYPE_F16) {
        return ggml_fp16_to_fp32(*(const ggml_fp16_t *) ptr);
    }

    return *(const float *) ptr;
}

static float load_exact_ref(const ggml_tensor * t, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const char * ptr = (const char *) t->data + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
    if (t->type == GGML_TYPE_F16) {
        return ggml_fp16_to_fp32(*(const ggml_fp16_t *) ptr);
    }

    return *(const float *) ptr;
}

static float load_mask_ref(const ggml_tensor * mask, int64_t row, int64_t token) {
    if (!mask) {
        return 0.0f;
    }

    const char * ptr = (const char *) mask->data + row*mask->nb[0] + token*mask->nb[1];
    if (mask->type == GGML_TYPE_F16) {
        return ggml_fp16_to_fp32(*(const ggml_fp16_t *) ptr);
    }

    return *(const float *) ptr;
}

static int32_t load_meta_ref(const ggml_tensor * meta, int64_t row, int64_t col) {
    return *(const int32_t *)((const char *) meta->data + row*meta->nb[0] + col*meta->nb[1]);
}

struct attn_case {
    ggml_context * ctx = nullptr;
    ggml_tensor * q = nullptr;
    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;
    ggml_tensor * mask = nullptr;
    ggml_tensor * codes = nullptr;
    ggml_tensor * meta = nullptr;
    ggml_tensor * wk = nullptr;
    ggml_tensor * wv = nullptr;
    ggml_tensor * params = nullptr;
    ggml_tensor * byte_idx = nullptr;
    ggml_tensor * out = nullptr;
    bool cache_layout = false;
    int64_t kv_capacity = 0;

    ~attn_case() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

struct attn_shape {
    int64_t d;
    int64_t n_token;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t n_kv;
    int64_t n_stream;
    int64_t r_layer;
    int64_t stride;
    int64_t n_code_rows;
    int64_t n_seq;
    int64_t n_meta;
    ggml_type kv_type;
    ggml_type w_type;
    ggml_type mask_type;
    bool use_mask;
    bool cache_layout = false;
    int64_t kv_capacity = 0;
};

static int64_t n_attn_params(int64_t n_head_kv, int64_t d) {
    return 2*n_head_kv + 2 + 2*n_head_kv*d;
}

static attn_case make_attn_case(const attn_shape & shape, bool no_alloc = false) {
    ggml_init_params params = {
        /*.mem_size   =*/ size_t(128) << 20,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ no_alloc,
    };

    attn_case res;
    res.ctx = ggml_init(params);
    res.cache_layout = shape.cache_layout;
    res.kv_capacity  = shape.kv_capacity != 0 ? shape.kv_capacity : shape.n_kv;

    const int64_t kv_alloc = shape.cache_layout ? res.kv_capacity : shape.n_kv;

    res.q        = ggml_new_tensor_4d(res.ctx, GGML_TYPE_F32, shape.d, shape.n_token, shape.n_head, 1);
    res.k        = ggml_new_tensor_4d(res.ctx, shape.kv_type, shape.d, kv_alloc, shape.n_head_kv, shape.n_stream);
    res.v        = ggml_new_tensor_4d(res.ctx, shape.kv_type, shape.d, kv_alloc, shape.n_head_kv, shape.n_stream);

    if (shape.cache_layout) {
        // Match the physical layout of llama_kv_cache: rows are n_embd_gqa wide,
        // heads are offsets within each row, and stream strides use the full capacity.
        for (ggml_tensor * t : { res.k, res.v }) {
            t->ne[1] = shape.n_kv;
            t->nb[1] = ggml_row_size(t->type, shape.d*shape.n_head_kv);
            t->nb[2] = ggml_row_size(t->type, shape.d);
            t->nb[3] = ggml_row_size(t->type, shape.d*shape.n_head_kv*kv_alloc);
        }
    }

    res.mask     = shape.use_mask ? ggml_new_tensor_4d(res.ctx, shape.mask_type, shape.n_kv, shape.n_token, 1, 1) : nullptr;
    res.codes    = ggml_new_tensor_2d(res.ctx, GGML_TYPE_I8, shape.stride, shape.n_code_rows);
    res.meta     = ggml_new_tensor_2d(res.ctx, GGML_TYPE_I32, shape.n_meta, 1 + shape.n_seq);
    res.wk       = ggml_new_tensor_3d(res.ctx, shape.w_type, shape.r_layer, shape.d, shape.n_head_kv);
    res.wv       = ggml_new_tensor_3d(res.ctx, shape.w_type, shape.d, shape.r_layer, shape.n_head_kv);
    res.params   = ggml_new_tensor_1d(res.ctx, GGML_TYPE_F32, n_attn_params(shape.n_head_kv, shape.d));
    res.byte_idx = ggml_new_tensor_1d(res.ctx, GGML_TYPE_I32, shape.r_layer/2);

    res.out = ggml_attn_kvbits(res.ctx, res.q, res.k, res.v, res.mask, res.codes, res.meta,
            res.wk, res.wv, res.params, res.byte_idx);

    return res;
}

static void reference_attn(const attn_case & tc, std::vector<float> & out) {
    const int64_t d         = tc.q->ne[0];
    const int64_t n_token   = tc.q->ne[1];
    const int64_t n_head    = tc.q->ne[2];
    const int64_t n_head_kv = tc.k->ne[2];
    const int64_t n_kv      = tc.k->ne[1];
    const int64_t r_layer   = tc.wk->ne[0];
    const int64_t half      = r_layer/2;
    const int64_t gqa       = n_head/n_head_kv;
    const float scale2      = LOG2E/sqrtf((float) d);

    const float * cp = (const float *) tc.params->data;
    const int64_t np_ck = 2*n_head_kv + 2;
    const int64_t np_cv = np_ck + n_head_kv*d;

    out.assign(d*n_head*n_token, 0.0f);

    std::vector<float> qh(r_layer);
    std::vector<float> z(r_layer);
    std::vector<float> scores;
    std::vector<int32_t> coded_rows;
    std::vector<float> u(r_layer);
    std::vector<float> probs;

    for (int64_t token = 0; token < n_token; ++token) {
        const int32_t seq_col = load_meta_ref(tc.meta, token, 0);
        const int64_t meta_col = 1 + seq_col;
        const int32_t stream = load_meta_ref(tc.meta, 0, meta_col);
        const int32_t n_coded = load_meta_ref(tc.meta, 1, meta_col);

        coded_rows.resize(n_coded);
        for (int32_t t = 0; t < n_coded; ++t) {
            coded_rows[t] = load_meta_ref(tc.meta, 2 + t, meta_col);
        }

        for (int64_t h = 0; h < n_head; ++h) {
            const int64_t hk = h/gqa;
            const float wk_scale = cp[hk];
            const float wv_scale = cp[n_head_kv + hk];
            const float k_scale  = cp[2*n_head_kv];
            const float v_scale  = cp[2*n_head_kv + 1];
            const float * ck_eff = cp + np_ck + hk*d;
            const float * cv     = cp + np_cv + hk*d;

            const float * qp = (const float *)((const char *) tc.q->data + token*tc.q->nb[1] + h*tc.q->nb[2]);

            for (int64_t r = 0; r < r_layer; ++r) {
                float acc = 0.0f;
                for (int64_t i = 0; i < d; ++i) {
                    acc += qp[i]*wk_scale*load_weight_ref(tc.wk, r, i, hk);
                }
                qh[r] = acc;
            }

            float ck = 0.0f;
            for (int64_t i = 0; i < d; ++i) {
                ck += qp[i]*ck_eff[i];
            }

            const int64_t n_scores = n_coded + n_kv;
            scores.assign(n_scores, -INFINITY);

            for (int32_t t = 0; t < n_coded; ++t) {
                const uint8_t * row = (const uint8_t *) tc.codes->data + (int64_t) coded_rows[t]*tc.codes->nb[1];
                for (int64_t ib = 0; ib < half; ++ib) {
                    const int32_t b = ((const int32_t *) tc.byte_idx->data)[ib];
                    const uint8_t byte = row[b];
                    z[ib]        = (float) ((byte & 15)*2 - 15);
                    z[half + ib] = (float) ((byte >> 4)*2 - 15);
                }

                float acc = ck;
                for (int64_t r = 0; r < r_layer; ++r) {
                    acc += qh[r]*z[r];
                }
                scores[t] = acc;
            }

            for (int64_t row = 0; row < n_kv; ++row) {
                const float mv = load_mask_ref(tc.mask, row, token);
                if (mv == -INFINITY) {
                    continue;
                }

                float acc = 0.0f;
                for (int64_t i = 0; i < d; ++i) {
                    acc += qp[i]*load_exact_ref(tc.k, i, row, hk, stream);
                }
                scores[n_coded + row] = scale2*k_scale*acc + LOG2E*mv;
            }

            float mx = -INFINITY;
            for (int64_t i = 0; i < n_scores; ++i) {
                mx = std::max(mx, scores[i]);
            }

            probs.assign(n_scores, 0.0f);
            float sum = 0.0f;
            for (int64_t i = 0; i < n_scores; ++i) {
                if (scores[i] != -INFINITY) {
                    probs[i] = exp2f(scores[i] - mx);
                    sum += probs[i];
                }
            }
            if (sum != 0.0f) {
                for (int64_t i = 0; i < n_scores; ++i) {
                    probs[i] /= sum;
                }
            }

            std::fill(u.begin(), u.end(), 0.0f);
            float cmass = 0.0f;
            for (int32_t t = 0; t < n_coded; ++t) {
                const float pw = probs[t];
                cmass += pw;

                const uint8_t * row = (const uint8_t *) tc.codes->data + (int64_t) coded_rows[t]*tc.codes->nb[1];
                for (int64_t ib = 0; ib < half; ++ib) {
                    const int32_t b = ((const int32_t *) tc.byte_idx->data)[ib];
                    const uint8_t byte = row[b];
                    z[ib]        = (float) ((byte & 15)*2 - 15);
                    z[half + ib] = (float) ((byte >> 4)*2 - 15);
                }
                for (int64_t r = 0; r < r_layer; ++r) {
                    u[r] += pw*z[r];
                }
            }

            for (int64_t i = 0; i < d; ++i) {
                float acc = 0.0f;
                for (int64_t r = 0; r < r_layer; ++r) {
                    acc += u[r]*load_weight_ref(tc.wv, i, r, hk);
                }
                acc = acc*wv_scale + cmass*cv[i];

                float oe = 0.0f;
                for (int64_t row = 0; row < n_kv; ++row) {
                    oe += probs[n_coded + row]*v_scale*load_exact_ref(tc.v, i, row, hk, stream);
                }

                out[i + d*h + d*n_head*token] = acc + oe;
            }
        }
    }
}

static bool compare_values(const char * name, int64_t n, const std::vector<float> & got, const std::vector<float> & expected, float tol) {
    GGML_ASSERT((int64_t) got.size() == n);
    GGML_ASSERT((int64_t) expected.size() == n);

    float max_abs = 0.0f;
    float max_rel = 0.0f;
    double dot = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    int64_t worst = 0;

    for (int64_t i = 0; i < n; ++i) {
        const float diff = fabsf(got[i] - expected[i]);
        if (diff > max_abs) {
            max_abs = diff;
            worst = i;
        }
        max_rel = std::max(max_rel, diff/(fabsf(expected[i]) + 1e-6f));
        dot += (double) got[i]*expected[i];
        na  += (double) got[i]*got[i];
        nb  += (double) expected[i]*expected[i];
    }

    const double cos = dot/(sqrt(na)*sqrt(nb) + 1e-12);
    const bool ok = max_abs <= tol && cos > 0.999999;

    printf("%s: %s maxabs=%.3e maxrel=%.3e cos=%.9f\n", name, ok ? "OK" : "FAIL", max_abs, max_rel, cos);
    if (!ok) {
        printf("  worst index %lld: got %.9g expected %.9g\n", (long long) worst, got[worst], expected[worst]);
    }

    return ok;
}

static attn_shape shape_from_case(const attn_case & tc) {
    return {
        tc.q->ne[0], tc.q->ne[1], tc.q->ne[2], tc.k->ne[2], tc.k->ne[1], tc.k->ne[3],
        tc.wk->ne[0], tc.codes->ne[0], tc.codes->ne[1], tc.meta->ne[1] - 1, tc.meta->ne[0],
        tc.k->type, tc.wk->type, tc.mask ? tc.mask->type : GGML_TYPE_F32, tc.mask != nullptr,
        tc.cache_layout, tc.kv_capacity,
    };
}

static bool copy_tensor_to_backend(ggml_tensor * dst, const ggml_tensor * src) {
    if (ggml_nbytes(dst) != ggml_nbytes(src)) {
        printf("backend tensor size mismatch for %s\n", src->name);
        return false;
    }
    ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    return true;
}

static bool compute_attn(attn_case & tc, std::vector<float> & got) {
    const int64_t n = ggml_nelements(tc.out);
    got.resize(n);

    if (g_backend == nullptr) {
        ggml_cgraph * gf = ggml_new_graph(tc.ctx);
        ggml_build_forward_expand(gf, tc.out);
        ggml_graph_compute_with_ctx(tc.ctx, gf, 4);
        memcpy(got.data(), tc.out->data, n*sizeof(float));
        return true;
    }

    attn_case btc = make_attn_case(shape_from_case(tc), true);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(btc.ctx, g_backend));
    if (!buf) {
        printf("failed to allocate backend tensors\n");
        return false;
    }

    bool copied = true;
    copied = copy_tensor_to_backend(btc.q,        tc.q)        && copied;
    copied = copy_tensor_to_backend(btc.k,        tc.k)        && copied;
    copied = copy_tensor_to_backend(btc.v,        tc.v)        && copied;
    copied = copy_tensor_to_backend(btc.codes,    tc.codes)    && copied;
    copied = copy_tensor_to_backend(btc.meta,     tc.meta)     && copied;
    copied = copy_tensor_to_backend(btc.wk,       tc.wk)       && copied;
    copied = copy_tensor_to_backend(btc.wv,       tc.wv)       && copied;
    copied = copy_tensor_to_backend(btc.params,   tc.params)   && copied;
    copied = copy_tensor_to_backend(btc.byte_idx, tc.byte_idx) && copied;
    if (tc.mask) {
        copied = copy_tensor_to_backend(btc.mask, tc.mask) && copied;
    }
    if (!copied) {
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph(btc.ctx);
    ggml_build_forward_expand(gf, btc.out);
    const ggml_status status = ggml_backend_graph_compute(g_backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        printf("backend graph compute failed: %s\n", ggml_status_to_string(status));
        return false;
    }

    ggml_backend_tensor_get(btc.out, got.data(), 0, n*sizeof(float));
    return true;
}

static bool run_attn_case(const char * name, attn_case & tc, float tol = 5e-5f, std::vector<float> * out = nullptr) {
    std::vector<float> got;
    if (!compute_attn(tc, got)) {
        printf("%s: FAIL backend compute\n", name);
        return false;
    }

    std::vector<float> expected;
    reference_attn(tc, expected);

    if (out) {
        *out = got;
    }
    return compare_values(name, ggml_nelements(tc.out), got, expected, tol);
}

static void fill_weight(ggml_tensor * t, int64_t i0, int64_t i1, int64_t i2, float value) {
    char * ptr = (char *) t->data + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2];
    if (t->type == GGML_TYPE_F16) {
        *(ggml_fp16_t *) ptr = ggml_fp32_to_fp16(value);
    } else {
        *(float *) ptr = value;
    }
}

static void fill_exact(ggml_tensor * t, int64_t i0, int64_t i1, int64_t i2, int64_t i3, float value) {
    char * ptr = (char *) t->data + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
    if (t->type == GGML_TYPE_F16) {
        *(ggml_fp16_t *) ptr = ggml_fp32_to_fp16(value);
    } else {
        *(float *) ptr = value;
    }
}

static void fill_mask(ggml_tensor * mask, int64_t row, int64_t token, float value) {
    if (!mask) {
        return;
    }

    char * ptr = (char *) mask->data + row*mask->nb[0] + token*mask->nb[1];
    if (mask->type == GGML_TYPE_F16) {
        *(ggml_fp16_t *) ptr = ggml_fp32_to_fp16(value);
    } else {
        *(float *) ptr = value;
    }
}

static void make_byte_indices(std::vector<int32_t> & dst, int64_t stride, int64_t half, int64_t g2, int64_t s2) {
    const int64_t local = stride - g2;

    dst.resize(half);
    for (int64_t i = 0; i < half; ++i) {
        dst[i] = i < g2 ? (int32_t) i : (int32_t) (g2 + (s2 - g2 + (i - g2))%local);
    }
}

struct synth_meta {
    std::vector<int32_t> token_seq;
    std::vector<int32_t> stream;
    std::vector<std::vector<int32_t>> rows;
};

static void fill_meta(ggml_tensor * meta, const synth_meta & src) {
    std::vector<int32_t> data(ggml_nelements(meta), -1);

    const int64_t nr = meta->ne[0];
    for (size_t i = 0; i < src.token_seq.size(); ++i) {
        data[i] = src.token_seq[i];
    }
    for (size_t s = 0; s < src.rows.size(); ++s) {
        const int64_t col = 1 + (int64_t) s;
        data[col*nr + 0] = src.stream[s];
        data[col*nr + 1] = (int32_t) src.rows[s].size();
        for (size_t i = 0; i < src.rows[s].size(); ++i) {
            data[col*nr + 2 + (int64_t) i] = src.rows[s][i];
        }
    }

    memcpy(meta->data, data.data(), data.size()*sizeof(int32_t));
}

static void fill_random_common(attn_case & tc, uint64_t seed, float exact_k_scale, float exact_v_scale) {
    const int64_t d = tc.q->ne[0];
    const int64_t n_token = tc.q->ne[1];
    const int64_t n_head = tc.q->ne[2];
    const int64_t n_head_kv = tc.k->ne[2];
    const int64_t n_kv = tc.k->ne[1];
    const int64_t n_stream = tc.k->ne[3];
    const int64_t r_layer = tc.wk->ne[0];

    uint64_t rng = seed;

    for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t t = 0; t < n_token; ++t) {
            for (int64_t i = 0; i < d; ++i) {
                ((float *) tc.q->data)[i + d*t + d*n_token*h] = 0.35f*frand(rng);
            }
        }
    }

    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t h = 0; h < n_head_kv; ++h) {
            for (int64_t row = 0; row < n_kv; ++row) {
                for (int64_t i = 0; i < d; ++i) {
                    fill_exact(tc.k, i, row, h, s, 0.25f*frand(rng));
                    fill_exact(tc.v, i, row, h, s, 0.30f*frand(rng));
                }
            }
        }
    }

    for (int64_t h = 0; h < n_head_kv; ++h) {
        for (int64_t i = 0; i < d; ++i) {
            for (int64_t r = 0; r < r_layer; ++r) {
                fill_weight(tc.wk, r, i, h, 0.05f*frand(rng));
                fill_weight(tc.wv, i, r, h, 0.05f*frand(rng));
            }
        }
    }

    float * cp = (float *) tc.params->data;
    for (int64_t h = 0; h < n_head_kv; ++h) {
        cp[h] = 0.75f + 0.20f*(float) h;
        cp[n_head_kv + h] = 0.85f + 0.15f*(float) h;
    }
    cp[2*n_head_kv] = exact_k_scale;
    cp[2*n_head_kv + 1] = exact_v_scale;

    const float scale2 = LOG2E/sqrtf((float) d);
    float * ck = cp + 2*n_head_kv + 2;
    float * cv = ck + n_head_kv*d;
    for (int64_t h = 0; h < n_head_kv; ++h) {
        for (int64_t i = 0; i < d; ++i) {
            const float ckv = 0.03f*frand(rng);
            const float mu  = 0.04f*frand(rng);
            ck[h*d + i] = ckv + scale2*mu;
            cv[h*d + i] = 0.03f*frand(rng);
        }
    }

    uint8_t * codes = (uint8_t *) tc.codes->data;
    for (int64_t i = 0; i < ggml_nelements(tc.codes); ++i) {
        const uint8_t lo = (uint8_t) ((rng >> 8) & 15);
        rng = rng*6364136223846793005ULL + 1442695040888963407ULL;
        const uint8_t hi = (uint8_t) ((rng >> 8) & 15);
        rng = rng*6364136223846793005ULL + 1442695040888963407ULL;
        codes[i] = lo | (hi << 4);
    }
}

static bool test_ring_causal() {
    const int64_t n_token = 4;
    const int64_t n_kv = 9;
    attn_shape shape = { 32, n_token, 4, 2, n_kv, 1, 24, 32, 24, 1, 32, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, true };
    attn_case tc = make_attn_case(shape);

    fill_random_common(tc, 1234, 1.15f, 0.90f);

    std::vector<int32_t> byte_idx;
    make_byte_indices(byte_idx, shape.stride, shape.r_layer/2, 4, 27);
    memcpy(tc.byte_idx->data, byte_idx.data(), byte_idx.size()*sizeof(int32_t));

    synth_meta meta = {
        /*.token_seq =*/ { 0, 0, 0, 0 },
        /*.stream    =*/ { 0 },
        /*.rows      =*/ {{ 3, 1, 7, 0, 9, 2, 11, 4, 5, 13, 8, 6, 15, 10, 12, 14, 16 }},
    };
    fill_meta(tc.meta, meta);

    for (int64_t token = 0; token < n_token; ++token) {
        const int64_t visible = n_kv - n_token + token;
        for (int64_t row = 0; row < n_kv; ++row) {
            fill_mask(tc.mask, row, token, row <= visible ? 0.0f : -INFINITY);
        }
    }

    return run_attn_case("ring wrap, causal multi-token", tc);
}

static bool test_exact_only() {
    attn_shape shape = { 32, 2, 4, 2, 7, 1, 24, 32, 4, 1, 8, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, false };
    attn_case tc = make_attn_case(shape);

    fill_random_common(tc, 2345, 1.0f, 1.0f);

    std::vector<int32_t> byte_idx;
    make_byte_indices(byte_idx, shape.stride, shape.r_layer/2, 4, 27);
    memcpy(tc.byte_idx->data, byte_idx.data(), byte_idx.size()*sizeof(int32_t));

    synth_meta meta = {
        /*.token_seq =*/ { 0, 0 },
        /*.stream    =*/ { 0 },
        /*.rows      =*/ {{}},
    };
    fill_meta(tc.meta, meta);

    return run_attn_case("n_coded = 0 exact-only, no mask", tc);
}

static bool test_multi_sequence() {
    const int64_t n_token = 5;
    attn_shape shape = { 24, n_token, 4, 2, 6, 2, 20, 28, 24, 2, 24, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, true };
    attn_case tc = make_attn_case(shape);

    fill_random_common(tc, 3456, 1.0f, 1.0f);

    std::vector<int32_t> byte_idx;
    make_byte_indices(byte_idx, shape.stride, shape.r_layer/2, 3, 24);
    memcpy(tc.byte_idx->data, byte_idx.data(), byte_idx.size()*sizeof(int32_t));

    synth_meta meta = {
        /*.token_seq =*/ { 0, 1, 0, 1, 0 },
        /*.stream    =*/ { 0, 1 },
        /*.rows      =*/ {{ 2, 8, 1, 13 }, { 5, 0, 11, 3, 17, 6 }},
    };
    fill_meta(tc.meta, meta);

    // exact positions 0..5 in both streams; tokens 0/2/4 use stream 0 positions 3/4/5,
    // tokens 1/3 use stream 1 positions 4/5. one finite bias checks conversion to exp2 units.
    const int pos0[5] = { 3, 4, 4, 5, 5 };
    for (int64_t token = 0; token < n_token; ++token) {
        const int32_t seq = meta.token_seq[token];
        for (int64_t row = 0; row < shape.n_kv; ++row) {
            float mv = row <= pos0[token] ? 0.0f : -INFINITY;
            if (seq == 1 && token == 1 && row == 1) {
                mv = 0.25f;
            }
            fill_mask(tc.mask, row, token, mv);
        }
    }

    return run_attn_case("multiple sequences and streams, ungrouped tokens", tc);
}

static bool test_cache_layout() {
    const int64_t n_token = 4;
    attn_shape shape = { 32, n_token, 4, 2, 7, 2, 24, 32, 24, 2, 32,
        GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, true, true, 11 };
    attn_case tc = make_attn_case(shape);

    fill_random_common(tc, 4567, 1.05f, 1.20f);

    std::vector<int32_t> byte_idx;
    make_byte_indices(byte_idx, shape.stride, shape.r_layer/2, 4, 27);
    memcpy(tc.byte_idx->data, byte_idx.data(), byte_idx.size()*sizeof(int32_t));

    synth_meta meta = {
        /*.token_seq =*/ { 0, 1, 0, 1 },
        /*.stream    =*/ { 0, 1 },
        /*.rows      =*/ {{ 2, 8, 1, 13 }, { 5, 0, 11, 3, 17 }},
    };
    fill_meta(tc.meta, meta);

    const int pos[4] = { 4, 5, 5, 6 };
    for (int64_t token = 0; token < n_token; ++token) {
        for (int64_t row = 0; row < shape.n_kv; ++row) {
            fill_mask(tc.mask, row, token, row <= pos[token] ? 0.0f : -INFINITY);
        }
    }

    return run_attn_case("llama KV cache strided layout", tc, 2e-4f);
}

static bool test_f16_varied_geometry() {
    attn_shape shape = { 16, 3, 6, 3, 6, 1, 16, 20, 16, 1, 16, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, true };
    attn_case tc = make_attn_case(shape);

    fill_random_common(tc, 4567, 1.05f, 1.20f);

    std::vector<int32_t> byte_idx;
    make_byte_indices(byte_idx, shape.stride, shape.r_layer/2, 2, 17);
    memcpy(tc.byte_idx->data, byte_idx.data(), byte_idx.size()*sizeof(int32_t));

    synth_meta meta = {
        /*.token_seq =*/ { 0, 0, 0 },
        /*.stream    =*/ { 0 },
        /*.rows      =*/ {{ 1, 4, 0, 9, 2 }},
    };
    fill_meta(tc.meta, meta);

    for (int64_t token = 0; token < shape.n_token; ++token) {
        const int64_t visible = shape.n_kv - shape.n_token + token;
        for (int64_t row = 0; row < shape.n_kv; ++row) {
            fill_mask(tc.mask, row, token, row <= visible ? 0.0f : -INFINITY);
        }
    }

    return run_attn_case("varied GQA and f16 tensors", tc, 2e-4f);
}

static void make_hadamard(std::vector<float> & rot, int64_t n) {
    rot.assign(n*n, 0.0f);
    rot[0] = 1.0f/sqrtf((float) n);

    for (int64_t step = 1; step < n; step *= 2) {
        for (int64_t i = 0; i < step; ++i) {
            for (int64_t j = 0; j < step; ++j) {
                const float v = rot[i*n + j];
                rot[(i + step)*n + j]         =  v;
                rot[i*n + (j + step)]         =  v;
                rot[(i + step)*n + (j + step)] = -v;
            }
        }
    }
}

static void rotate_dim0(float * data, int64_t n_dim0, int64_t n_rows, int64_t n_outer, const std::vector<float> & rot, int64_t n_rot) {
    std::vector<float> src(data, data + n_dim0*n_rows*n_outer);

    for (int64_t outer = 0; outer < n_outer; ++outer) {
        for (int64_t row = 0; row < n_rows; ++row) {
            for (int64_t b = 0; b < n_dim0; b += n_rot) {
                for (int64_t i = 0; i < n_rot; ++i) {
                    float acc = 0.0f;
                    for (int64_t j = 0; j < n_rot; ++j) {
                        acc += rot[i*n_rot + j]*src[(b + j) + n_dim0*(row + n_rows*outer)];
                    }
                    data[(b + i) + n_dim0*(row + n_rows*outer)] = acc;
                }
            }
        }
    }
}

static void rotate_wk(float * data, int64_t r_layer, int64_t d, int64_t n_head, const std::vector<float> & rot, int64_t n_rot) {
    std::vector<float> src(data, data + r_layer*d*n_head);

    for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t r = 0; r < r_layer; ++r) {
            for (int64_t b = 0; b < d; b += n_rot) {
                for (int64_t i = 0; i < n_rot; ++i) {
                    float acc = 0.0f;
                    for (int64_t j = 0; j < n_rot; ++j) {
                        acc += rot[i*n_rot + j]*src[r + r_layer*((b + j) + d*h)];
                    }
                    data[r + r_layer*((b + i) + d*h)] = acc;
                }
            }
        }
    }
}

static bool test_rotation_invariance() {
    attn_shape shape = { 32, 3, 4, 2, 7, 1, 24, 32, 18, 1, 24, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, true };
    attn_case base = make_attn_case(shape);
    attn_case rotc = make_attn_case(shape);

    fill_random_common(base, 5678, 1.10f, 0.95f);
    fill_random_common(rotc, 5678, 1.10f, 0.95f);

    for (auto * tc : { &base, &rotc }) {
        std::vector<int32_t> byte_idx;
        make_byte_indices(byte_idx, shape.stride, shape.r_layer/2, 4, 27);
        memcpy(tc->byte_idx->data, byte_idx.data(), byte_idx.size()*sizeof(int32_t));

        synth_meta meta = {
            /*.token_seq =*/ { 0, 0, 0 },
            /*.stream    =*/ { 0 },
            /*.rows      =*/ {{ 1, 4, 0, 9, 2, 12 }},
        };
        fill_meta(tc->meta, meta);

        for (int64_t token = 0; token < shape.n_token; ++token) {
            const int64_t visible = shape.n_kv - shape.n_token + token;
            for (int64_t row = 0; row < shape.n_kv; ++row) {
                fill_mask(tc->mask, row, token, row <= visible ? 0.0f : -INFINITY);
            }
        }
    }

    const int64_t n_rot = 16;
    std::vector<float> rot;
    make_hadamard(rot, n_rot);

    rotate_dim0((float *) rotc.q->data, shape.d, shape.n_token, shape.n_head, rot, n_rot);
    rotate_dim0((float *) rotc.k->data, shape.d, shape.n_kv, shape.n_head_kv, rot, n_rot);
    rotate_dim0((float *) rotc.v->data, shape.d, shape.n_kv, shape.n_head_kv, rot, n_rot);

    rotate_wk((float *) rotc.wk->data, shape.r_layer, shape.d, shape.n_head_kv, rot, n_rot);
    rotate_dim0((float *) rotc.wv->data, shape.d, shape.r_layer, shape.n_head_kv, rot, n_rot);

    float * cp = (float *) rotc.params->data;
    float * ck = cp + 2*shape.n_head_kv + 2;
    float * cv = ck + shape.n_head_kv*shape.d;
    rotate_dim0(ck, shape.d, 1, shape.n_head_kv, rot, n_rot);
    rotate_dim0(cv, shape.d, 1, shape.n_head_kv, rot, n_rot);

    std::vector<float> out0;
    std::vector<float> out1;
    bool ok = run_attn_case("rotation invariance, unrotated reference", base, 5e-5f, &out0);
    ok = run_attn_case("rotation invariance, rotated inputs", rotc, 5e-5f, &out1) && ok;

    rotate_dim0(out1.data(), shape.d, shape.n_head, shape.n_token, rot, n_rot);

    float max_abs = 0.0f;
    for (size_t i = 0; i < out0.size(); ++i) {
        max_abs = std::max(max_abs, fabsf(out0[i] - out1[i]));
    }

    const bool invariant = max_abs < 2e-5f;
    printf("rotation-invariant coded+exact attention: %s maxabs=%.3e\n", invariant ? "OK" : "FAIL", max_abs);

    return ok && invariant;
}

static bool json_number_after(const std::string & text, const std::string & key, size_t pos, double & value) {
    pos = text.find(key, pos);
    if (pos == std::string::npos) {
        return false;
    }
    pos = text.find(':', pos + key.size());
    if (pos == std::string::npos) {
        return false;
    }
    ++pos;
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\n' || text[pos] == '\t')) {
        ++pos;
    }

    char * end = nullptr;
    value = strtod(text.c_str() + pos, &end);
    return end != text.c_str() + pos;
}

static bool make_golden_byte_indices(int64_t s2, std::vector<int32_t> & dst) {
    constexpr int64_t stride = 256;
    constexpr int64_t half = 192;
    constexpr int64_t g2 = 32;
    make_byte_indices(dst, stride, half, g2, s2);
    return true;
}

static bool test_golden_capture(const std::string & dir, int layer, const char * kind, int n_coded, double s2) {
    constexpr int64_t H_q = 32;
    constexpr int64_t H_kv = 2;
    constexpr int64_t d = 128;
    constexpr int64_t n_exact = 132;
    constexpr int64_t stride = 256;
    constexpr int64_t r_layer = 384;
    constexpr float scale2 = 0.12751743082459868f;

    attn_shape shape = { d, 1, H_q, H_kv, n_exact, 1, r_layer, stride, n_coded, 1, n_coded + 2,
        GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32, false };
    attn_case tc = make_attn_case(shape);

    const std::string base = dir + "/L" + std::to_string(layer) + "-" + kind + "-n" + std::to_string(n_coded);
    const std::string cbase = dir + "/codec-L" + std::to_string(layer);

    std::vector<float> q, kx, vx, rope_m, out_ref;
    std::vector<uint8_t> zp;
    std::vector<float> WK, WV, sK, sV, cK, cV, mu;

    if (!load_raw(base + ".q.bin", q, H_q*d) ||
        !load_raw(base + ".zp.bin", zp, (size_t) n_coded*stride) ||
        !load_raw(base + ".kx.bin", kx, H_kv*n_exact*d) ||
        !load_raw(base + ".vx.bin", vx, H_kv*n_exact*d) ||
        !load_raw(base + ".rope_m.bin", rope_m, (size_t) n_coded*H_kv*d) ||
        !load_raw(base + ".out.bin", out_ref, H_q*d) ||
        !load_raw(cbase + ".WK.bin", WK, H_kv*d*r_layer) ||
        !load_raw(cbase + ".WV.bin", WV, H_kv*r_layer*d) ||
        !load_raw(cbase + ".sK.bin", sK, H_kv) ||
        !load_raw(cbase + ".sV.bin", sV, H_kv) ||
        !load_raw(cbase + ".cK_f.bin", cK, H_kv*d) ||
        !load_raw(cbase + ".cV_f.bin", cV, H_kv*d) ||
        !load_raw(cbase + ".mu.bin", mu, H_kv*d)) {
        return false;
    }

    for (int64_t t = 0; t < n_coded; ++t) {
        for (int64_t h = 0; h < H_kv; ++h) {
            for (int64_t i = 0; i < d; ++i) {
                if (rope_m[(t*H_kv + h)*d + i] != mu[h*d + i]) {
                    printf("golden capture L%d-%s: rope_m is not constant mu\n", layer, kind);
                    return false;
                }
            }
        }
    }

    // the raw capture arrays have exactly the contiguous byte order of the ggml-layout weights
    memcpy(tc.wk->data, WK.data(), WK.size()*sizeof(float));
    memcpy(tc.wv->data, WV.data(), WV.size()*sizeof(float));
    memcpy(tc.q->data, q.data(), q.size()*sizeof(float));
    memcpy(tc.codes->data, zp.data(), zp.size());

    for (int64_t h = 0; h < H_kv; ++h) {
        for (int64_t row = 0; row < n_exact; ++row) {
            for (int64_t i = 0; i < d; ++i) {
                fill_exact(tc.k, i, row, h, 0, kx[(h*n_exact + row)*d + i]);
                fill_exact(tc.v, i, row, h, 0, vx[(h*n_exact + row)*d + i]);
            }
        }
    }

    float * cp = (float *) tc.params->data;
    for (int64_t h = 0; h < H_kv; ++h) {
        cp[h] = sK[h];
        cp[H_kv + h] = sV[h];
    }
    cp[2*H_kv] = 1.0f;
    cp[2*H_kv + 1] = 1.0f;

    float * ck_eff = cp + 2*H_kv + 2;
    float * cv_out = ck_eff + H_kv*d;
    for (int64_t h = 0; h < H_kv; ++h) {
        for (int64_t i = 0; i < d; ++i) {
            ck_eff[h*d + i] = cK[h*d + i] + scale2*mu[h*d + i];
            cv_out[h*d + i] = cV[h*d + i];
        }
    }

    std::vector<int32_t> byte_idx;
    make_golden_byte_indices((int64_t) s2, byte_idx);
    memcpy(tc.byte_idx->data, byte_idx.data(), byte_idx.size()*sizeof(int32_t));

    synth_meta meta = {
        /*.token_seq =*/ { 0 },
        /*.stream    =*/ { 0 },
        /*.rows      =*/ {std::vector<int32_t>(n_coded)},
    };
    for (int32_t i = 0; i < n_coded; ++i) {
        meta.rows[0][i] = i;
    }
    fill_meta(tc.meta, meta);

    std::vector<float> got;
    if (!compute_attn(tc, got)) {
        printf("golden decode L%d-%s-n%d: FAIL backend compute\n", layer, kind, n_coded);
        return false;
    }

    std::vector<float> expected(out_ref.begin(), out_ref.end());
    char name[128];
    snprintf(name, sizeof(name), "golden decode L%d-%s-n%d", layer, kind, n_coded);

    return compare_values(name, ggml_nelements(tc.out), got, expected, 5e-5f);
}

static bool test_golden_captures(const std::string & dir) {
    std::ifstream manifest_in(dir + "/manifest.json");
    if (!manifest_in) {
        printf("golden decode captures: no manifest.json in %s\n", dir.c_str());
        return false;
    }

    const std::string manifest((std::istreambuf_iterator<char>(manifest_in)), std::istreambuf_iterator<char>());
    if (manifest.find("muse-kvbits-captures-v1") == std::string::npos || manifest.find("rope_m_mode") == std::string::npos) {
        printf("golden decode captures: unsupported manifest in %s\n", dir.c_str());
        return false;
    }

    bool ok = true;
    for (int layer : { 3, 27, 43, 51 }) {
        const std::string lkey = "\"" + std::to_string(layer) + "\"";
        const size_t lpos = manifest.find(lkey);
        double s2 = 0.0;
        if (lpos == std::string::npos || !json_number_after(manifest, "\"s2\"", lpos, s2)) {
            printf("golden decode captures: missing s2 for layer %d\n", layer);
            return false;
        }

        ok = test_golden_capture(dir, layer, "boundary", 16,   s2) && ok;
        ok = test_golden_capture(dir, layer, "typical",  384,  s2) && ok;
        ok = test_golden_capture(dir, layer, "long",     1024, s2) && ok;
    }

    printf("golden decode captures: %s\n", ok ? "all captures passed" : "FAIL");
    return ok;
}

static ggml_backend_ptr init_backend(const char * name) {
    ggml_backend_load_all();

    std::string names;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * dev_name = ggml_backend_dev_name(dev);
        if (!names.empty()) {
            names += ", ";
        }
        names += dev_name;
        if (strcmp(dev_name, name) == 0) {
            ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
            if (!backend) {
                printf("failed to initialize backend %s\n", name);
            }
            return backend;
        }
    }

    printf("no backend named %s (available: %s)\n", name, names.c_str());
    return ggml_backend_ptr();
}

int main(int argc, char ** argv) {
    const char * backend_name = nullptr;
    const char * capture_dir = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            backend_name = argv[++i];
        } else if (capture_dir == nullptr) {
            capture_dir = argv[i];
        } else {
            printf("usage: %s [-b backend-device] [muse-capture-dir]\n", argv[0]);
            return 2;
        }
    }

    ggml_backend_ptr backend;
    if (backend_name) {
        backend = init_backend(backend_name);
        if (!backend) {
            return 2;
        }
        g_backend = backend.get();
        printf("test-kvbits-attn: backend %s\n", ggml_backend_name(g_backend));
    }

    int nfail = 0;

    nfail += !test_ring_causal();
    nfail += !test_exact_only();
    nfail += !test_multi_sequence();
    nfail += !test_cache_layout();
    nfail += !test_f16_varied_geometry();
    nfail += !test_rotation_invariance();

    if (capture_dir) {
        nfail += !test_golden_captures(capture_dir);
    }

    if (nfail != 0) {
        printf("test-kvbits-attn: %d failures\n", nfail);
        return 1;
    }

    printf("test-kvbits-attn: all tests passed\n");
    return 0;
}
