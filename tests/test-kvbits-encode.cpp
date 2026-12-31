// test-kvbits-encode.cpp: validate the CPU kvbits encoder against an independent scalar reference.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static float frand(uint64_t & state) {
    state = state*6364136223846793005ULL + 1442695040888963407ULL;
    return (float) ((state >> 33) & 0xffffff)/(float) 0x800000 - 1.0f;
}

static int32_t round_half_even_ref(float x) {
    const float lo = floorf(x);
    const float frac = x - lo;

    int32_t res = (int32_t) lo;
    if (frac > 0.5f || (frac == 0.5f && (res & 1) != 0)) {
        res += 1;
    }

    return res;
}

static float tensor_f32(const ggml_tensor * t, int64_t i0, int64_t i1, int64_t i2) {
    const char * ptr = (const char *) t->data + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2];
    if (t->type == GGML_TYPE_F16) {
        return ggml_fp16_to_fp32(*(const ggml_fp16_t *) ptr);
    }

    return *(const float *) ptr;
}

static void reference_encode(
        const ggml_tensor * x,
        const ggml_tensor * ef,
        const ggml_tensor * ef_peak,
        const ggml_tensor * var_idx,
        const ggml_tensor * e_bias,
        const ggml_tensor * dst_idxs,
        int32_t levels,
        uint8_t * out) {
    const int64_t kv_dim  = x->ne[0];
    const int64_t n_token = x->ne[1];
    const int64_t n_codec = x->ne[2];
    const int64_t r_layer = ef->ne[0];
    const int64_t r       = e_bias->ne[0];
    const int64_t stride   = r/2;
    const int32_t top      = levels - 1;
    const int32_t q_offset = (16 - levels)/2;

    std::vector<float> h(r);
    std::vector<float> y(r_layer);

    for (int64_t t = 0; t < n_token; ++t) {
        std::fill(h.begin(), h.end(), 0.0f);

        for (int64_t l = 0; l < n_codec; ++l) {
            std::fill(y.begin(), y.end(), 0.0f);

            for (int64_t j = 0; j < kv_dim; ++j) {
                const float xv = tensor_f32(x, j, t, l);
                for (int64_t i = 0; i < r_layer; ++i) {
                    y[i] += xv*tensor_f32(ef, i, j, l);
                }
            }

            const float peak = ((const float *) ef_peak->data)[l];
            const int32_t * vi = (const int32_t *) ((const char *) var_idx->data + l*var_idx->nb[1]);
            for (int64_t i = 0; i < r_layer; ++i) {
                h[vi[i]] += y[i]*peak;
            }
        }

        const float * eb = (const float *) e_bias->data;
        for (int64_t i = 0; i < r; ++i) {
            h[i] += eb[i];
        }

        const int64_t row = ((const int64_t *) dst_idxs->data)[t];
        uint8_t * dst = out + row*stride;
        for (int64_t i = 0; i < r; i += 2) {
            const auto quantize = [top, q_offset](float v) {
                const float c = (v + top)*0.5f;
                const float vc = !(c >= 0.0f) ? 0.0f : std::min(c, (float) top);
                return (uint8_t) (round_half_even_ref(vc) + q_offset);
            };

            const uint8_t n0 = quantize(h[i]);
            const uint8_t n1 = quantize(h[i + 1]);
            dst[i/2] = n0 | (n1 << 4);
        }
    }
}

struct test_shape {
    int64_t kv_dim;
    int64_t n_token;
    int64_t n_codec;
    int64_t r_layer;
    int64_t r;
    int64_t n_rows;
    int32_t flush_block;
    int32_t levels;
    ggml_type ef_type;
};

struct test_tensors {
    ggml_context * ctx = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * ef = nullptr;
    ggml_tensor * ef_peak = nullptr;
    ggml_tensor * var_idx = nullptr;
    ggml_tensor * e_bias = nullptr;
    ggml_tensor * dst_idxs = nullptr;
    ggml_tensor * codes = nullptr;

    ~test_tensors() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

static test_tensors make_tensors(const test_shape & shape) {
    ggml_init_params params = {
        /*.mem_size   =*/ size_t(64) << 20,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ false,
    };

    test_tensors res;
    res.ctx = ggml_init(params);

    res.x       = ggml_new_tensor_3d(res.ctx, GGML_TYPE_F32, shape.kv_dim, shape.n_token, shape.n_codec);
    res.ef      = ggml_new_tensor_3d(res.ctx, shape.ef_type, shape.r_layer, shape.kv_dim, shape.n_codec);
    res.ef_peak = ggml_new_tensor_1d(res.ctx, GGML_TYPE_F32, shape.n_codec);
    res.var_idx = ggml_new_tensor_2d(res.ctx, GGML_TYPE_I32, shape.r_layer, shape.n_codec);
    res.e_bias  = ggml_new_tensor_1d(res.ctx, GGML_TYPE_F32, shape.r);
    res.dst_idxs = ggml_new_tensor_1d(res.ctx, GGML_TYPE_I64, shape.n_token);
    res.codes   = ggml_new_tensor_2d(res.ctx, GGML_TYPE_I8, shape.r/2, shape.n_rows);

    return res;
}

static bool run_case(const char * name, const test_shape & shape, const std::vector<int64_t> & rows, uint64_t seed) {
    test_tensors tt = make_tensors(shape);

    uint64_t rng = seed;
    for (int64_t i = 0; i < ggml_nelements(tt.x); ++i) {
        ((float *) tt.x->data)[i] = 0.7f*frand(rng);
    }
    for (int64_t i = 0; i < ggml_nelements(tt.ef); ++i) {
        const float v = 0.4f*frand(rng);
        if (tt.ef->type == GGML_TYPE_F16) {
            ((ggml_fp16_t *) tt.ef->data)[i] = ggml_fp32_to_fp16(v);
        } else {
            ((float *) tt.ef->data)[i] = v;
        }
    }
    for (int64_t i = 0; i < shape.n_codec; ++i) {
        ((float *) tt.ef_peak->data)[i] = 0.75f + 0.25f*(float) i;
    }
    for (int64_t l = 0; l < shape.n_codec; ++l) {
        for (int64_t i = 0; i < shape.r_layer; ++i) {
            ((int32_t *) tt.var_idx->data)[l*shape.r_layer + i] = (int32_t) ((i*7 + l*3)%shape.r);
        }
    }
    for (int64_t i = 0; i < shape.r; ++i) {
        ((float *) tt.e_bias->data)[i] = 0.15f*frand(rng);
    }
    for (int64_t i = 0; i < shape.n_token; ++i) {
        ((int64_t *) tt.dst_idxs->data)[i] = rows[i];
    }

    memset(tt.codes->data, 0xa5, ggml_nbytes(tt.codes));

    ggml_tensor * encoded = ggml_kvbits_encode(tt.ctx, tt.x, tt.ef, tt.ef_peak, tt.var_idx, tt.e_bias,
            tt.dst_idxs, tt.codes, shape.flush_block, shape.levels);

    ggml_cgraph * gf = ggml_new_graph(tt.ctx);
    ggml_build_forward_expand(gf, encoded);
    ggml_graph_compute_with_ctx(tt.ctx, gf, 4);

    std::vector<uint8_t> expected(ggml_nbytes(tt.codes), 0xa5);
    reference_encode(tt.x, tt.ef, tt.ef_peak, tt.var_idx, tt.e_bias, tt.dst_idxs, shape.levels, expected.data());

    const bool ok = memcmp(tt.codes->data, expected.data(), expected.size()) == 0;
    printf("%s: %s\n", name, ok ? "OK" : "FAIL");

    if (!ok) {
        const uint8_t * got = (const uint8_t *) tt.codes->data;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (got[i] != expected[i]) {
                printf("  first mismatch at byte %zu: got 0x%02x, expected 0x%02x\n", i, got[i], expected[i]);
                break;
            }
        }
    }

    return ok;
}

static bool test_ties() {
    const int64_t kv_dim = 8;
    const int64_t r = 8;
    test_shape shape = { kv_dim, 2, 1, r, r, 4, 2, 16, GGML_TYPE_F32 };
    test_tensors tt = make_tensors(shape);

    const float h0[8] = { -14.0f, -12.0f, -10.0f, -16.0f, 16.0f, 14.0f, 0.0f, 2.0f };
    const float h1[8] = { -100.0f, 100.0f, -15.1f, 15.1f, -15.0f, 15.0f, -14.999f, 14.999f };

    for (int64_t i = 0; i < kv_dim; ++i) {
        for (int64_t j = 0; j < kv_dim; ++j) {
            ((float *) tt.ef->data)[j*kv_dim + i] = i == j ? 1.0f : 0.0f;
        }
        ((int32_t *) tt.var_idx->data)[i] = (int32_t) i;
        ((float *) tt.x->data)[i] = h0[i];
        ((float *) tt.x->data)[kv_dim + i] = h1[i];
    }

    ((float *) tt.ef_peak->data)[0] = 1.0f;
    memset(tt.e_bias->data, 0, ggml_nbytes(tt.e_bias));
    ((int64_t *) tt.dst_idxs->data)[0] = 3;
    ((int64_t *) tt.dst_idxs->data)[1] = 1;
    memset(tt.codes->data, 0xa5, ggml_nbytes(tt.codes));

    ggml_tensor * encoded = ggml_kvbits_encode(tt.ctx, tt.x, tt.ef, tt.ef_peak, tt.var_idx, tt.e_bias,
            tt.dst_idxs, tt.codes, shape.flush_block, shape.levels);

    ggml_cgraph * gf = ggml_new_graph(tt.ctx);
    ggml_build_forward_expand(gf, encoded);
    ggml_graph_compute_with_ctx(tt.ctx, gf, 2);

    std::vector<uint8_t> expected(ggml_nbytes(tt.codes), 0xa5);
    reference_encode(tt.x, tt.ef, tt.ef_peak, tt.var_idx, tt.e_bias, tt.dst_idxs, shape.levels, expected.data());

    const uint8_t hard0[4] = { 0x20, 0x02, 0xef, 0x88 };
    const uint8_t * got = (const uint8_t *) tt.codes->data;

    bool ok = memcmp(got, expected.data(), expected.size()) == 0;
    ok = ok && memcmp(got + 3*shape.r/2, hard0, sizeof(hard0)) == 0;

    printf("half-even ties and saturation: %s\n", ok ? "OK" : "FAIL");
    if (!ok) {
        printf("  row 3 got %02x %02x %02x %02x, expected %02x %02x %02x %02x\n",
                got[12], got[13], got[14], got[15], hard0[0], hard0[1], hard0[2], hard0[3]);
    }

    return ok;
}

static bool test_coarse_levels() {
    test_shape shape = { 1, 1, 1, 4, 4, 2, 1, 8, GGML_TYPE_F32 };
    test_tensors tt = make_tensors(shape);

    ((float *) tt.x->data)[0] = 1.0f;
    for (int64_t i = 0; i < 4; ++i) {
        ((float *) tt.ef->data)[i] = 1.0f;
        ((int32_t *) tt.var_idx->data)[i] = (int32_t) i;
    }
    ((float *) tt.ef_peak->data)[0] = 1.0f;

    const float bias[4] = { -8.0f, -6.0f, 6.0f, -1.0f };
    memcpy(tt.e_bias->data, bias, sizeof(bias));
    ((int64_t *) tt.dst_idxs->data)[0] = 1;
    memset(tt.codes->data, 0xa5, ggml_nbytes(tt.codes));

    ggml_tensor * encoded = ggml_kvbits_encode(tt.ctx, tt.x, tt.ef, tt.ef_peak, tt.var_idx, tt.e_bias,
            tt.dst_idxs, tt.codes, shape.flush_block, shape.levels);

    ggml_cgraph * gf = ggml_new_graph(tt.ctx);
    ggml_build_forward_expand(gf, encoded);
    ggml_graph_compute_with_ctx(tt.ctx, gf, 1);

    const uint8_t * got = (const uint8_t *) tt.codes->data;
    const bool ok = got[0] == 0xa5 && got[1] == 0xa5 && got[2] == 0x54 && got[3] == 0x8b;

    printf("coarse odd-lattice levels: %s\n", ok ? "OK" : "FAIL");
    if (!ok) {
        printf("  row 1 got %02x %02x, expected 54 8b\n", got[2], got[3]);
    }

    return ok;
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

static bool test_golden_block(const std::string & dir, const char * tag,
        const std::vector<float> & ef_src, const std::vector<int32_t> & vi_src, const std::vector<float> & eb_src) {
    constexpr int64_t B       = 16;
    constexpr int64_t n_codec = 13;
    constexpr int64_t n_head  = 2;
    constexpr int64_t d       = 128;
    constexpr int64_t kv_dim  = 2*n_head*d;
    constexpr int64_t r_layer = 384;
    constexpr int64_t r       = 512;

    test_shape shape = { kv_dim, B, n_codec, r_layer, r, B, 16, 16, GGML_TYPE_F32 };
    test_tensors tt = make_tensors(shape);

    const std::string prefix = dir + "/" + tag;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<uint8_t> zp_ref;
    if (!load_raw(prefix + ".k.bin",  k,      B*n_codec*n_head*d) ||
        !load_raw(prefix + ".v.bin",  v,      B*n_codec*n_head*d) ||
        !load_raw(prefix + ".zp.bin", zp_ref, B*r/2)) {
        return false;
    }

    float * ef = (float *) tt.ef->data;
    for (int64_t l = 0; l < n_codec; ++l) {
        for (int64_t j = 0; j < kv_dim; ++j) {
            for (int64_t i = 0; i < r_layer; ++i) {
                ef[i + r_layer*j + r_layer*kv_dim*l] = ef_src[(l*kv_dim + j)*r_layer + i];
            }
        }
    }

    int32_t * var_idx = (int32_t *) tt.var_idx->data;
    for (int64_t l = 0; l < n_codec; ++l) {
        for (int64_t i = 0; i < r_layer; ++i) {
            var_idx[i + r_layer*l] = vi_src[l*r_layer + i];
        }
    }

    std::fill((float *) tt.ef_peak->data, (float *) tt.ef_peak->data + n_codec, 1.0f);
    memcpy(tt.e_bias->data, eb_src.data(), r*sizeof(float));

    float * x = (float *) tt.x->data;
    for (int64_t l = 0; l < n_codec; ++l) {
        for (int64_t t = 0; t < B; ++t) {
            for (int64_t h = 0; h < n_head; ++h) {
                for (int64_t i = 0; i < d; ++i) {
                    const int64_t src = ((t*n_codec + l)*n_head + h)*d + i;
                    x[h*d + i             + kv_dim*t + kv_dim*B*l] = k[src];
                    x[n_head*d + h*d + i  + kv_dim*t + kv_dim*B*l] = v[src];
                }
            }
        }
    }

    int64_t * dst_idxs = (int64_t *) tt.dst_idxs->data;
    for (int64_t i = 0; i < B; ++i) {
        dst_idxs[i] = i;
    }
    memset(tt.codes->data, 0xa5, ggml_nbytes(tt.codes));

    ggml_tensor * encoded = ggml_kvbits_encode(tt.ctx, tt.x, tt.ef, tt.ef_peak, tt.var_idx, tt.e_bias,
            tt.dst_idxs, tt.codes, shape.flush_block, shape.levels);

    ggml_cgraph * gf = ggml_new_graph(tt.ctx);
    ggml_build_forward_expand(gf, encoded);
    ggml_graph_compute_with_ctx(tt.ctx, gf, 4);

    const uint8_t * got = (const uint8_t *) tt.codes->data;
    const size_t n_bytes = zp_ref.size();
    size_t n_bad = 0;
    size_t first = n_bytes;
    for (size_t i = 0; i < n_bytes; ++i) {
        if (got[i] != zp_ref[i]) {
            if (first == n_bytes) {
                first = i;
            }
            ++n_bad;
        }
    }

    const bool ok = n_bad == 0;
    printf("golden encode %s: %s (%zu/%zu bytes exact)\n", tag, ok ? "OK" : "FAIL", n_bytes - n_bad, n_bytes);
    if (!ok) {
        printf("  first mismatch at byte %zu: got 0x%02x, expected 0x%02x\n", first, got[first], zp_ref[first]);
    }

    return ok;
}

static bool test_golden_captures(const std::string & dir) {
    std::ifstream manifest_in(dir + "/manifest.json");
    if (!manifest_in) {
        printf("golden encode captures: no manifest.json in %s\n", dir.c_str());
        return false;
    }

    const std::string manifest((std::istreambuf_iterator<char>(manifest_in)), std::istreambuf_iterator<char>());
    if (manifest.find("muse-kvbits-captures-v1") == std::string::npos || manifest.find("encode_captures") == std::string::npos) {
        printf("golden encode captures: unsupported manifest in %s\n", dir.c_str());
        return false;
    }

    constexpr int64_t n_codec = 13;
    constexpr int64_t kv_dim  = 512;
    constexpr int64_t r_layer = 384;
    constexpr int64_t r       = 512;

    std::vector<float> ef_src;
    std::vector<int32_t> vi_src;
    std::vector<float> eb_src;
    if (!load_raw(dir + "/codec-encode.E_f.bin",     ef_src, n_codec*kv_dim*r_layer) ||
        !load_raw(dir + "/codec-encode.var_idx.bin", vi_src, n_codec*r_layer) ||
        !load_raw(dir + "/codec-encode.e_bias.bin",  eb_src, r)) {
        return false;
    }

    bool ok = true;
    for (const char * tag : { "encode-b0-pos4-19", "encode-b1-pos20-35", "encode-b2-pos36-51" }) {
        ok = test_golden_block(dir, tag, ef_src, vi_src, eb_src) && ok;
    }

    printf("golden encode captures: %s\n", ok ? "all blocks exact" : "FAIL");
    return ok;
}

int main(int argc, char ** argv) {
    int nfail = 0;

    nfail += !test_ties();
    nfail += !test_coarse_levels();

    nfail += !run_case("scatter overlap, non-contiguous destination rows, f16",
            { 12, 6, 3, 9, 10, 14, 2, 16, GGML_TYPE_F16 }, { 7, 2, 9, 5, 12, 0 }, 1234);

    nfail += !run_case("scatter overlap, non-contiguous destination rows, f32",
            { 12, 6, 3, 9, 10, 14, 2, 8, GGML_TYPE_F32 }, { 7, 2, 9, 5, 12, 0 }, 5678);

    nfail += !run_case("muse-like dimensions",
            { 512, 2, 13, 384, 512, 20, 2, 16, GGML_TYPE_F16 }, { 7, 12 }, 9012);

    if (argc > 2) {
        printf("usage: %s [muse-capture-dir]\n", argv[0]);
        return 2;
    }
    if (argc == 2) {
        nfail += !test_golden_captures(argv[1]);
    }

    if (nfail != 0) {
        printf("test-kvbits-encode: %d failures\n", nfail);
        return 1;
    }

    printf("test-kvbits-encode: all tests passed\n");
    return 0;
}
