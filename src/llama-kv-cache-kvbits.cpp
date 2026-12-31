#include "llama-kv-cache-kvbits.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

static constexpr uint32_t KVBITS_STATE_MAGIC   = 0x5356424b; // KBVS
static constexpr uint32_t KVBITS_STATE_VERSION = 1;

static void kvbits_copy_tensor_bytes(ggml_tensor * dst, const ggml_tensor * src, size_t offset) {
    std::vector<uint8_t> data(ggml_nbytes(src));

    GGML_ASSERT(offset + data.size() <= ggml_nbytes(dst));

    ggml_backend_tensor_get(src, data.data(), 0, data.size());
    ggml_backend_tensor_set(dst, data.data(), offset, data.size());
}

static uint32_t kvbits_n_rows(uint32_t kv_size, uint32_t n_seq_max) {
    const uint64_t res = (uint64_t) kv_size*n_seq_max;
    if (res > UINT32_MAX) {
        throw std::runtime_error("kvbits code cache is too large");
    }

    return (uint32_t) res;
}

static uint32_t kvbits_encode_plan_cap(uint32_t n_seq_max, uint32_t n_ubatch, uint32_t n_ctx, uint32_t flush_block) {
    const uint64_t n_ubatch_eff = std::max<uint32_t>(1, std::min(n_ubatch, n_ctx));
    const uint64_t padded = ((n_ubatch_eff + flush_block - 1)/flush_block)*flush_block;
    if (n_seq_max == 0 || padded > UINT32_MAX/n_seq_max) {
        throw std::runtime_error("kvbits encode plan is too large");
    }

    return (uint32_t) (n_seq_max*padded);
}

//
// llama_kvbits_code_state
//

llama_kvbits_code_state::llama_kvbits_code_state(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                     uint32_t kv_size,
                     uint32_t n_seq_max) :
    n_cells(kv_size),
    n_rows(kvbits_n_rows(kv_size, n_seq_max)),
    stride(hparams.kvbits.r/2),
    ctxs_bufs(no_alloc) {

    const auto & kvbits = hparams.kvbits;

    GGML_ASSERT(kvbits.n_codec > 0);
    GGML_ASSERT(kvbits.r%2 == 0);
    GGML_ASSERT(n_seq_max > 0);

    if (n_rows > (uint32_t) std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("kvbits code cache is too large for i32 row indices");
    }

    const int64_t r       = kvbits.r;
    const int64_t r_layer = kvbits.r_layer;
    const int64_t kv_dim  = 2*kvbits.h_kv*kvbits.d;
    const int64_t n_codec = kvbits.n_codec;

    const int32_t il0 = kvbits.codec_layers[0];
    GGML_ASSERT(il0 >= 0 && il0 < (int32_t) model.hparams.n_layer());
    GGML_ASSERT(model.layers[il0].kvbits.ef != nullptr);

    const ggml_type ef_type = model.layers[il0].kvbits.ef->type;
    if (ef_type != GGML_TYPE_F16 && ef_type != GGML_TYPE_F32) {
        throw std::runtime_error(format("invalid kvbits encoder weight type %s", ggml_type_name(ef_type)));
    }

    ggml_init_params params = {
        /*.mem_size   =*/ size_t(16*ggml_tensor_overhead()),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error("failed to create ggml context for kvbits state");
    }

    codes   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8,  stride,  n_rows);
    ef      = ggml_new_tensor_3d(ctx.get(), ef_type, r_layer, kv_dim, n_codec);
    ef_peak = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_codec);
    var_idx = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, r_layer, n_codec);
    e_bias  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, r);

    ggml_set_name(codes,   "kvbits_codes");
    ggml_set_name(ef,      "kvbits_encode_ef");
    ggml_set_name(ef_peak, "kvbits_encode_ef_peak");
    ggml_set_name(var_idx, "kvbits_encode_var_idx");
    ggml_set_name(e_bias,  "kvbits_encode_e_bias");

    ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), ggml_backend_cpu_buffer_type(), "kvbits codec state");

    LLAMA_LOG_INFO("%s: %10s KVBits state buffer size = %8.2f MiB (%u rows x %u bytes)\n",
            __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0, n_rows, stride);

    if (no_alloc) {
        return;
    }

    for (int64_t i = 0; i < n_codec; ++i) {
        const int32_t il = kvbits.codec_layers[i];
        GGML_ASSERT(il >= 0 && il < (int32_t) model.hparams.n_layer());

        const auto & src = model.layers[il].kvbits;

        GGML_ASSERT(src.ef      != nullptr);
        GGML_ASSERT(src.ef_peak != nullptr);
        GGML_ASSERT(src.var_idx != nullptr);

        if (src.ef->type != ef_type) {
            throw std::runtime_error("kvbits encoder weight types differ across codec layers");
        }
        GGML_ASSERT(src.ef_peak->type == GGML_TYPE_F32);
        GGML_ASSERT(src.var_idx->type == GGML_TYPE_I32);

        GGML_ASSERT(src.ef->ne[0]      == r_layer);
        GGML_ASSERT(src.ef->ne[1]      == kv_dim);
        GGML_ASSERT(src.var_idx->ne[0] == r_layer);

        kvbits_copy_tensor_bytes(ef,      src.ef,      i*ggml_nbytes(src.ef));
        kvbits_copy_tensor_bytes(var_idx, src.var_idx, i*ggml_nbytes(src.var_idx));
        kvbits_copy_tensor_bytes(ef_peak, src.ef_peak, i*sizeof(float));
    }

    for (int64_t i = 0; i < r_layer*kv_dim*n_codec; ++i) {
        float value;
        if (ef_type == GGML_TYPE_F16) {
            value = ggml_fp16_to_fp32(((const ggml_fp16_t *) ef->data)[i]);
        } else {
            value = ((const float *) ef->data)[i];
        }
        if (!std::isfinite(value)) {
            throw std::runtime_error(format("invalid kvbits encoder weight at index %lld", (long long) i));
        }
    }

    const float * ef_peak_data = (const float *) ef_peak->data;
    for (int64_t i = 0; i < n_codec; ++i) {
        if (!(ef_peak_data[i] > 0.0f) || !std::isfinite(ef_peak_data[i])) {
            throw std::runtime_error(format("invalid kvbits encoder peak at index %lld", (long long) i));
        }
    }

    const int32_t * var_idx_data = (const int32_t *) var_idx->data;
    for (int64_t i = 0; i < r_layer*n_codec; ++i) {
        if (var_idx_data[i] < 0 || var_idx_data[i] >= r) {
            throw std::runtime_error(format("invalid kvbits var_idx value %d at index %lld", var_idx_data[i], (long long) i));
        }
    }

    GGML_ASSERT(model.kvbits_e_bias != nullptr);
    GGML_ASSERT(model.kvbits_e_bias->type == GGML_TYPE_F32);
    GGML_ASSERT(model.kvbits_e_bias->ne[0] == r);

    kvbits_copy_tensor_bytes(e_bias, model.kvbits_e_bias, 0);

    const float * e_bias_data = (const float *) e_bias->data;
    for (int64_t i = 0; i < r; ++i) {
        if (!std::isfinite(e_bias_data[i])) {
            throw std::runtime_error(format("invalid kvbits encoder bias at index %lld", (long long) i));
        }
    }
}

void llama_kvbits_code_state::clear(llama_seq_id seq_id, bool data) {
    if (!data) {
        return;
    }

    if (seq_id >= 0) {
        const int64_t row = row_index(seq_id, 0);
        ggml_backend_tensor_memset(codes, 0, row*stride, (size_t) n_cells*stride);
        return;
    }

    ggml_backend_tensor_memset(codes, 0, 0, (size_t) n_rows*stride);
}

void llama_kvbits_code_state::copy_row(int64_t src, int64_t dst) const {
    GGML_ASSERT(src >= 0 && src < n_rows);
    GGML_ASSERT(dst >= 0 && dst < n_rows);
    GGML_ASSERT(src != dst);

    if (ctxs_bufs.no_alloc) {
        return;
    }

    std::vector<uint8_t> data(stride);

    ggml_backend_tensor_get(codes, data.data(), src*stride, stride);
    ggml_backend_tensor_set(codes, data.data(), dst*stride, stride);
}

uint32_t llama_kvbits_code_state::get_n_cells() const {
    return n_cells;
}

uint32_t llama_kvbits_code_state::get_n_rows() const {
    return n_rows;
}

uint32_t llama_kvbits_code_state::get_stride() const {
    return stride;
}

int64_t llama_kvbits_code_state::row_index(llama_seq_id seq_id, uint32_t row) const {
    GGML_ASSERT(seq_id >= 0);
    GGML_ASSERT(row < n_cells);
    GGML_ASSERT((int64_t) seq_id*n_cells + row < n_rows);

    return (int64_t) seq_id*n_cells + row;
}

ggml_tensor * llama_kvbits_code_state::get_codes() const {
    return codes;
}

ggml_tensor * llama_kvbits_code_state::get_ef() const {
    return ef;
}

ggml_tensor * llama_kvbits_code_state::get_ef_peak() const {
    return ef_peak;
}

ggml_tensor * llama_kvbits_code_state::get_var_idx() const {
    return var_idx;
}

ggml_tensor * llama_kvbits_code_state::get_e_bias() const {
    return e_bias;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kvbits_code_state::memory_breakdown() const {
    return ctxs_bufs.memory_breakdown();
}

//
// llama_kv_cache_kvbits
//

uint32_t llama_kv_cache_kvbits::get_n_code_rows_per_seq() const {
    return code_state->get_n_cells();
}

uint32_t llama_kv_cache_kvbits::get_n_coded(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < seqs.size());

    return (uint32_t) seqs[seq_id].coded.size();
}

bool llama_kv_cache_kvbits::is_coded(llama_seq_id seq_id, llama_pos pos) const {
    GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < seqs.size());

    return seqs[seq_id].coded.count(pos) != 0;
}

void llama_kv_cache_kvbits::get_coded_rows(llama_seq_id seq_id, int32_t * dst) const {
    GGML_ASSERT(seq_id >= 0 && (uint32_t) seq_id < seqs.size());

    const auto & coded = seqs[seq_id].coded;
    for (const auto & [pos, row] : coded) {
        GGML_UNUSED(pos);

        const int64_t dst_row = code_state->row_index(seq_id, row);
        GGML_ASSERT(dst_row <= std::numeric_limits<int32_t>::max());
        *dst++ = (int32_t) dst_row;
    }
}

ggml_tensor * llama_kv_cache_kvbits::get_wk_rot(int32_t il) const {
    const auto it = codec_rots.find(il);
    return it == codec_rots.end() ? nullptr : it->second.wk;
}

ggml_tensor * llama_kv_cache_kvbits::get_wv_rot(int32_t il) const {
    const auto it = codec_rots.find(il);
    return it == codec_rots.end() ? nullptr : it->second.wv;
}

ggml_tensor * llama_kv_cache_kvbits::get_ck_rot(int32_t il) const {
    const auto it = codec_rots.find(il);
    return it == codec_rots.end() ? nullptr : it->second.ck;
}

ggml_tensor * llama_kv_cache_kvbits::get_cv_rot(int32_t il) const {
    const auto it = codec_rots.find(il);
    return it == codec_rots.end() ? nullptr : it->second.cv;
}

ggml_tensor * llama_kv_cache_kvbits::get_mu_rot(int32_t il) const {
    const auto it = codec_rots.find(il);
    return it == codec_rots.end() ? nullptr : it->second.mu;
}

void llama_kv_cache_kvbits::seq_state::clear() {
    sinks.clear();
    coded.clear();
    free_rows.clear();
    next_row = 0;
}

llama_kv_cache_kvbits::llama_kv_cache_kvbits(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share) :
    llama_kv_cache_kvbits(model, no_alloc, model.hparams, type_k, type_v, v_trans, offload, swa_full, unified,
            kv_size, n_seq_max, n_ubatch, mem_other, filter, reuse, share) {
}

llama_kv_cache_kvbits::llama_kv_cache_kvbits(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share) :
    unified(unified),
    n_seq_max(n_seq_max),
    n_ubatch(n_ubatch),
    n_ctx(kv_size),
    sinks(hparams.kvbits.sinks),
    window(hparams.kvbits.window),
    flush_block(hparams.kvbits.flush_block),
    codec_rot_bufs(no_alloc) {

    GGML_ASSERT(hparams.kvbits.n_codec > 0);
    GGML_ASSERT(flush_block > 0);

    if (mem_other) {
        throw std::runtime_error("kvbits does not support shared KV cache memory");
    }

    // the non-flash path stores V transposed and the encoder gathers it one scalar at a time
    if (v_trans && ggml_blck_size(type_v) != 1) {
        throw std::runtime_error(format("kvbits does not support block-quantized transposed V cache type %s", ggml_type_name(type_v)));
    }

    // chain filters
    const layer_filter_cb filter_base = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return hparams.kvbits.is_codec[il];
    };

    const layer_filter_cb filter_swa  = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return  hparams.is_swa(il);
    };

    const uint64_t exact_seq = (uint64_t) sinks + window + 2*(uint64_t) flush_block;
    const uint64_t exact_need = unified ? n_seq_max*exact_seq + n_ubatch : exact_seq + n_ubatch;
    const uint32_t size_base = (uint32_t) std::min<uint64_t>(kv_size, std::max<uint64_t>(1, exact_need));

    // note: the SWA cache is always padded to 256 for performance
    //       https://github.com/ggml-org/llama.cpp/issues/17037
    uint32_t size_swa = GGML_PAD(std::min<uint64_t>(kv_size, (uint64_t) hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);

    // when using full-size SWA cache, we set the SWA cache size to be equal to the base cache size
    if (swa_full) {
        LLAMA_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                __func__, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");

        size_swa = kv_size;
    }

    LLAMA_LOG_INFO("%s: creating non-SWA KV cache, size = %u cells (kvbits exact target = %llu cells)\n",
            __func__, size_base, (unsigned long long) exact_need);

    kv_base = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v,
            v_trans, offload, unified, size_base, n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, nullptr, filter_base, reuse, share);

    const uint64_t n_exact_rows = (uint64_t) kv_base->get_size()*kv_base->get_n_stream();
    const uint64_t n_embd_v = hparams.n_embd_v_gqa_max();
    if (n_exact_rows > (uint64_t) std::numeric_limits<int32_t>::max() ||
        (v_trans && n_embd_v > 0 && n_exact_rows > (uint64_t) std::numeric_limits<int32_t>::max()/n_embd_v)) {
        throw std::runtime_error("kvbits exact cache is too large for i32 gather indices");
    }

    kv_base->set_cell_evict_cb([this](const llama_kv_cells & cells, uint32_t idx) {
        return can_evict_exact(cells, idx);
    });

    init_codec_rotation(model, hparams);

    LLAMA_LOG_INFO("%s: creating     SWA KV cache, size = %u cells\n", __func__, size_swa);

    kv_swa = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v,
            v_trans, offload, unified, size_swa, n_seq_max,
            hparams.n_swa, hparams.swa_type, nullptr, filter_swa, reuse, share);

    code_state = std::make_unique<llama_kvbits_code_state>(model, no_alloc, hparams, kv_size, n_seq_max);

    seqs.resize(n_seq_max);
    prepare_seqs.resize(n_seq_max);
}

static std::vector<float> kvbits_read_tensor_f32(const ggml_tensor * tensor) {
    GGML_ASSERT(ggml_is_contiguous(tensor));
    GGML_ASSERT(tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_F16);

    std::vector<float> res(ggml_nelements(tensor));

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, res.data(), 0, res.size()*sizeof(float));
        return res;
    }

    std::vector<ggml_fp16_t> tmp(res.size());
    ggml_backend_tensor_get(tensor, tmp.data(), 0, tmp.size()*sizeof(ggml_fp16_t));
    for (size_t i = 0; i < res.size(); ++i) {
        res[i] = ggml_fp16_to_fp32(tmp[i]);
    }

    return res;
}

static void kvbits_write_tensor_f32(ggml_tensor * tensor, const std::vector<float> & data) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    GGML_ASSERT((size_t) ggml_nelements(tensor) == data.size());

    ggml_backend_tensor_set(tensor, data.data(), 0, data.size()*sizeof(float));
}

static void kvbits_rotate_dim0(std::vector<float> & data, int64_t n_dim0, int64_t n_rows, int64_t n_head, const std::vector<float> & rot) {
    const int64_t n_rot = (int64_t) sqrtf((float) rot.size());
    GGML_ASSERT(n_rot*n_rot == (int64_t) rot.size());
    GGML_ASSERT(n_dim0%n_rot == 0);

    const std::vector<float> src = data;
    for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t row = 0; row < n_rows; ++row) {
            for (int64_t b = 0; b < n_dim0; b += n_rot) {
                for (int64_t i = 0; i < n_rot; ++i) {
                    float acc = 0.0f;
                    for (int64_t j = 0; j < n_rot; ++j) {
                        acc += rot[i*n_rot + j]*src[(b + j) + n_dim0*(row + n_rows*h)];
                    }
                    data[(b + i) + n_dim0*(row + n_rows*h)] = acc;
                }
            }
        }
    }
}

static void kvbits_rotate_wk(std::vector<float> & data, int64_t r_layer, int64_t d, int64_t n_head, const std::vector<float> & rot) {
    const int64_t n_rot = (int64_t) sqrtf((float) rot.size());
    GGML_ASSERT(n_rot*n_rot == (int64_t) rot.size());
    GGML_ASSERT(d%n_rot == 0);

    const std::vector<float> src = data;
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

void llama_kv_cache_kvbits::init_codec_rotation(const llama_model & model, const llama_hparams & hparams) {
    const auto k_rot = kv_base->get_k_rot();
    const auto v_rot = kv_base->get_v_rot();

    bool needed = false;
    for (int32_t il = 0; il < (int32_t) hparams.n_layer_all; ++il) {
        if (hparams.kvbits.is_codec[il] && (k_rot[il] || v_rot[il])) {
            needed = true;
            break;
        }
    }
    if (!needed) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ size_t(5*hparams.kvbits.n_codec*ggml_tensor_overhead()),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        throw std::runtime_error("failed to create ggml context for rotated kvbits constants");
    }

    for (int32_t il = 0; il < (int32_t) hparams.n_layer_all; ++il) {
        if (!hparams.kvbits.is_codec[il]) {
            continue;
        }

        const auto & kb = model.layers[il].kvbits;
        auto & dst = codec_rots[il];

        if (k_rot[il]) {
            dst.wk = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, kb.wk->ne[0], kb.wk->ne[1], kb.wk->ne[2]);
            dst.ck = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kb.ck->ne[0], kb.ck->ne[1]);
            dst.mu = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kb.mu->ne[0], kb.mu->ne[1]);
            ggml_format_name(dst.wk, "kvbits_wk_rot_l%d", il);
            ggml_format_name(dst.ck, "kvbits_ck_rot_l%d", il);
            ggml_format_name(dst.mu, "kvbits_mu_rot_l%d", il);
        }

        if (v_rot[il]) {
            dst.wv = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, kb.wv->ne[0], kb.wv->ne[1], kb.wv->ne[2]);
            dst.cv = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kb.cv->ne[0], kb.cv->ne[1]);
            ggml_format_name(dst.wv, "kvbits_wv_rot_l%d", il);
            ggml_format_name(dst.cv, "kvbits_cv_rot_l%d", il);
        }
    }

    ggml_backend_buffer_t buf = codec_rot_bufs.emplace(std::move(ctx), ggml_backend_cpu_buffer_type(), "rotated kvbits constants");
    LLAMA_LOG_INFO("%s: %10s rotated codec constants size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);

    if (codec_rot_bufs.no_alloc) {
        return;
    }

    for (const auto & [il, dst] : codec_rots) {
        const auto & kb = model.layers[il].kvbits;

        if (dst.wk) {
            const auto rot = kvbits_read_tensor_f32(k_rot[il]);
            const int64_t r_layer = kb.wk->ne[0];
            const int64_t d       = kb.wk->ne[1];
            const int64_t n_head  = kb.wk->ne[2];

            auto wk = kvbits_read_tensor_f32(kb.wk);
            auto ck = kvbits_read_tensor_f32(kb.ck);
            auto mu = kvbits_read_tensor_f32(kb.mu);

            kvbits_rotate_wk(wk, r_layer, d, n_head, rot);
            kvbits_rotate_dim0(ck, d, 1, n_head, rot);
            kvbits_rotate_dim0(mu, d, 1, n_head, rot);

            kvbits_write_tensor_f32(dst.wk, wk);
            kvbits_write_tensor_f32(dst.ck, ck);
            kvbits_write_tensor_f32(dst.mu, mu);
        }

        if (dst.wv) {
            const auto rot = kvbits_read_tensor_f32(v_rot[il]);
            const int64_t d      = kb.wv->ne[0];
            const int64_t r_layer = kb.wv->ne[1];
            const int64_t n_head = kb.wv->ne[2];

            auto wv = kvbits_read_tensor_f32(kb.wv);
            auto cv = kvbits_read_tensor_f32(kb.cv);

            kvbits_rotate_dim0(wv, d, r_layer, n_head, rot);
            kvbits_rotate_dim0(cv, d, 1, n_head, rot);

            kvbits_write_tensor_f32(dst.wv, wv);
            kvbits_write_tensor_f32(dst.cv, cv);
        }
    }
}

std::vector<llama_kv_cache_kvbits::seq_state> & llama_kv_cache_kvbits::active_seqs() {
    return prepare_active ? prepare_seqs : seqs;
}

const std::vector<llama_kv_cache_kvbits::seq_state> & llama_kv_cache_kvbits::active_seqs() const {
    return prepare_active ? prepare_seqs : seqs;
}

uint32_t llama_kv_cache_kvbits::alloc_code_row(seq_state & state) const {
    if (!state.free_rows.empty()) {
        const uint32_t row = *state.free_rows.begin();
        state.free_rows.erase(state.free_rows.begin());
        return row;
    }

    if (state.next_row >= code_state->get_n_cells()) {
        return UINT32_MAX;
    }

    return state.next_row++;
}

bool llama_kv_cache_kvbits::can_evict_exact(const llama_kv_cells & cells, uint32_t idx) const {
    const llama_pos pos = cells.pos_get(idx);
    const auto & seq_set = cells.seq_get_all(idx);

    for (llama_seq_id seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
        if (!seq_set.test(seq_id)) {
            continue;
        }

        if (seq_id < 0 || (uint32_t) seq_id >= active_seqs().size()) {
            return false;
        }

        const auto & state = active_seqs()[seq_id];

        if (state.sinks.count(pos) != 0) {
            return false;
        }

        const auto it = state.coded.find(pos);
        if (it == state.coded.end()) {
            return false;
        }

        // window membership dominates: an exact row that is visible in the window is never evictable
        const llama_pos pos_max = cells.seq_pos_max(seq_id);
        if (pos_max >= 0 && (int64_t) pos >= (int64_t) pos_max + 1 - window) {
            return false;
        }
    }

    return true;
}

void llama_kv_cache_kvbits::record_arrivals(std::vector<seq_state> & states, const llama_ubatch & ubatch) const {
    if (sinks == 0) {
        return;
    }

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos pos = ubatch.pos[i];

        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[i][s];
            if (seq_id < 0 || (uint32_t) seq_id >= states.size()) {
                continue;
            }

            auto & state = states[seq_id];
            if (state.sinks.size() < sinks) {
                state.sinks.insert(pos);
            }
        }
    }
}

void llama_kv_cache_kvbits::plan_encode(std::vector<seq_state> & states, llama_kvbits_encode_plan & plan, llama_seq_id seq_id, uint32_t n_plan_max) const {
    if (seq_id < 0 || (uint32_t) seq_id >= states.size()) {
        return;
    }

    const auto & cells = kv_base->get_cells(seq_id);
    const llama_pos pos_max = cells.seq_pos_max(seq_id);
    if (pos_max < 0) {
        return;
    }

    const int64_t frontier = (int64_t) pos_max + 1;
    const int64_t threshold = frontier - window;

    std::vector<std::pair<llama_pos, uint32_t>> candidates;

    for (const auto & [pos, cell] : cells.seq_pos_get(seq_id)) {
        if ((int64_t) pos >= threshold) {
            break;
        }

        auto & state = states[seq_id];

        if (state.sinks.count(pos) != 0 || state.coded.count(pos) != 0) {
            continue;
        }

        candidates.emplace_back(pos, cell);
    }

    auto & state = states[seq_id];

    size_t first = 0;
    while (first + flush_block <= candidates.size() && plan.size() + flush_block <= n_plan_max &&
            state.free_rows.size() + (state.next_row < code_state->get_n_cells() ? code_state->get_n_cells() - state.next_row : 0) >= flush_block) {
        uint32_t n_run = 1;
        while (n_run < flush_block && first + n_run < candidates.size() &&
                (int64_t) candidates[first + n_run].first - candidates[first].first == n_run) {
            ++n_run;
        }

        if (n_run < flush_block) {
            first += n_run;
            continue;
        }

        for (uint32_t i = 0; i < flush_block; ++i) {
            const auto [pos, cell] = candidates[first + i];
            const uint32_t row = alloc_code_row(state);

            GGML_ASSERT(row != UINT32_MAX);

            state.coded[pos] = row;

            const uint32_t strm = kv_base->get_stream(seq_id);
            const uint64_t src_row64 = (uint64_t) strm*kv_base->get_size() + cell;
            if (src_row64 > (uint64_t) std::numeric_limits<int32_t>::max()) {
                throw std::runtime_error("kvbits exact row index is too large");
            }
            const int32_t src_row = (int32_t) src_row64;
            const int64_t dst_row = code_state->row_index(seq_id, row);

            plan.seqs.push_back(seq_id);
            plan.positions.push_back(pos);
            plan.src_rows.push_back(src_row);
            plan.code_rows.push_back(row);
            plan.dst_rows.push_back(dst_row);
        }

        first += flush_block;
    }
}

void llama_kv_cache_kvbits::prepare_hook(const std::vector<llama_ubatch> & ubatches, uint32_t i, const llama_ubatch & ubatch) {
    GGML_ASSERT(prepare_active);

    while (prepare_applied < i) {
        record_arrivals(prepare_seqs, ubatches[prepare_applied]);
        ++prepare_applied;
    }

    auto & plan = prepare_plans[i];
    plan = {};

    const uint32_t n_plan_max = kvbits_encode_plan_cap(n_seq_max, n_ubatch, n_ctx, flush_block);
    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        plan_encode(prepare_seqs, plan, ubatch.seq_id_unq[s], n_plan_max);
    }

    GGML_ASSERT(plan.size()%flush_block == 0);
}

bool llama_kv_cache_kvbits::commit_encode_plan(const llama_kvbits_encode_plan & plan) {
    if (plan.size()%flush_block != 0) {
        return false;
    }

    if (plan.seqs.size()      != plan.size() ||
        plan.positions.size() != plan.size() ||
        plan.src_rows.size()  != plan.size() ||
        plan.code_rows.size() != plan.size() ||
        plan.dst_rows.size()  != plan.size()) {
        return false;
    }

    std::set<std::pair<llama_seq_id, llama_pos>> plan_positions;
    std::set<std::pair<llama_seq_id, uint32_t>> plan_rows;

    for (size_t i = 0; i < plan.size(); ++i) {
        const llama_seq_id seq_id = plan.seqs[i];
        if (seq_id < 0 || (uint32_t) seq_id >= seqs.size()) {
            return false;
        }

        const auto & state = seqs[seq_id];
        const llama_pos pos = plan.positions[i];
        const uint32_t row = plan.code_rows[i];

        if (row >= code_state->get_n_cells() || plan.dst_rows[i] != code_state->row_index(seq_id, row)) {
            return false;
        }

        const uint32_t kv_size = kv_base->get_size();
        const int32_t src_row = plan.src_rows[i];
        if (src_row < 0 || (uint32_t) src_row >= kv_size*kv_base->get_n_stream()) {
            return false;
        }

        const uint32_t strm = (uint32_t) src_row/kv_size;
        const uint32_t cell = (uint32_t) src_row%kv_size;
        if (strm != kv_base->get_stream(seq_id)) {
            return false;
        }

        const auto & cells = kv_base->get_cells(seq_id);
        if (!cells.seq_has(cell, seq_id) || cells.pos_get(cell) != pos) {
            return false;
        }

        if (state.coded.count(pos) != 0 ||
            (row < state.next_row && state.free_rows.count(row) == 0) ||
            !plan_positions.emplace(std::make_pair(seq_id, pos)).second ||
            !plan_rows.emplace(std::make_pair(seq_id, row)).second) {
            return false;
        }
    }

    for (size_t i = 0; i < plan.size(); ++i) {
        auto & state = seqs[plan.seqs[i]];
        const uint32_t row = plan.code_rows[i];

        state.coded[plan.positions[i]] = row;
        state.free_rows.erase(row);
        state.next_row = std::max(state.next_row, row + 1);
    }

    return true;
}

llama_memory_context_ptr llama_kv_cache_kvbits::prepare_batch(std::vector<llama_ubatch> && ubatches) {
    prepare_seqs = seqs;
    prepare_plans.clear();
    prepare_plans.resize(ubatches.size());
    prepare_applied = 0;
    prepare_active = true;

    const auto prepare_hook = [this, &ubatches](uint32_t i, const llama_ubatch & ubatch) {
        this->prepare_hook(ubatches, i, ubatch);
    };

    llama_kv_cache::slot_info_vec_t sinfos_base;
    try {
        sinfos_base = kv_base->prepare(ubatches, prepare_hook);
    } catch (...) {
        prepare_active = false;
        prepare_plans.clear();
        throw;
    }

    prepare_active = false;

    if (sinfos_base.empty()) {
        prepare_plans.clear();
        return std::make_unique<llama_kv_cache_kvbits_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    auto sinfos_swa = kv_swa->prepare(ubatches);
    if (sinfos_swa.empty()) {
        prepare_plans.clear();
        return std::make_unique<llama_kv_cache_kvbits_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    assert(sinfos_base.size() == sinfos_swa.size());

    return std::make_unique<llama_kv_cache_kvbits_context>(
            this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches), std::move(prepare_plans));
}

void llama_kv_cache_kvbits::clear(bool data) {
    kv_base->clear(data);
    kv_swa ->clear(data);

    code_state->clear(-1, data);

    for (auto & state : seqs) {
        state.clear();
    }
}

void llama_kv_cache_kvbits::seq_state_clear(llama_seq_id seq_id) {
    if (seq_id < 0) {
        for (auto & state : seqs) {
            state.clear();
        }
        return;
    }

    if ((uint32_t) seq_id < seqs.size()) {
        seqs[seq_id].clear();
    }
}

void llama_kv_cache_kvbits::seq_state_rm(seq_state & state, llama_pos p0, llama_pos p1) const {
    for (auto it = state.coded.lower_bound(p0); it != state.coded.end() && it->first < p1; ) {
        state.free_rows.insert(it->second);
        it = state.coded.erase(it);
    }

    for (auto it = state.sinks.lower_bound(p0); it != state.sinks.end() && *it < p1; ) {
        it = state.sinks.erase(it);
    }
}

bool llama_kv_cache_kvbits::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    bool res = true;

    res = res & kv_base->seq_rm(seq_id, p0, p1);
    res = res & kv_swa ->seq_rm(seq_id, p0, p1);

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        if ((uint32_t) seq_id < seqs.size()) {
            seq_state_rm(seqs[seq_id], p0, p1);

            if (seqs[seq_id].coded.empty() && kv_base->seq_pos_max(seq_id) < 0) {
                seqs[seq_id].clear();
            }
        }
    } else {
        for (auto & state : seqs) {
            seq_state_rm(state, p0, p1);
        }

        if (p0 == 0 && p1 == std::numeric_limits<llama_pos>::max()) {
            for (auto & state : seqs) {
                state.clear();
            }
        }
    }

    return res;
}

void llama_kv_cache_kvbits::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }

    const llama_pos p0_inp = p0;
    const llama_pos p1_inp = p1;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    GGML_ASSERT(seq_id_src >= 0 && (uint32_t) seq_id_src < seqs.size());
    GGML_ASSERT(seq_id_dst >= 0 && (uint32_t) seq_id_dst < seqs.size());

    auto & src = seqs[seq_id_src];
    auto & dst = seqs[seq_id_dst];

    const bool clear_dst = kv_base->get_stream(seq_id_src) != kv_base->get_stream(seq_id_dst);

    // compressed-only source positions have no exact rows in the destination, so the copy must fit completely
    std::set<llama_pos> coded_union;
    if (!clear_dst) {
        for (const auto & [pos, row] : dst.coded) {
            GGML_UNUSED(row);
            coded_union.insert(pos);
        }
    }
    for (const auto & [pos, row] : src.coded) {
        GGML_UNUSED(row);
        if (pos >= p0 && pos < p1) {
            coded_union.insert(pos);
        }
    }
    if (coded_union.size() > code_state->get_n_cells()) {
        throw std::runtime_error("kvbits sequence copy does not fit in the compressed cache");
    }

    kv_base->seq_cp(seq_id_src, seq_id_dst, p0_inp, p1_inp);
    kv_swa ->seq_cp(seq_id_src, seq_id_dst, p0_inp, p1_inp);

    // cross-stream copies replace the destination exact cache instead of merging with it
    if (clear_dst) {
        dst.clear();
    }

    for (const llama_pos pos : src.sinks) {
        if (pos >= p0 && pos < p1) {
            dst.sinks.insert(pos);
        }
    }

    for (const auto & [pos, row_src] : src.coded) {
        if (pos < p0 || pos >= p1) {
            continue;
        }

        const auto it_old = dst.coded.find(pos);
        if (it_old != dst.coded.end()) {
            dst.free_rows.insert(it_old->second);
            dst.coded.erase(it_old);
        }

        const uint32_t row_dst = alloc_code_row(dst);
        GGML_ASSERT(row_dst != UINT32_MAX);

        dst.coded[pos] = row_dst;
        code_state->copy_row(code_state->row_index(seq_id_src, row_src), code_state->row_index(seq_id_dst, row_dst));
    }
}

void llama_kv_cache_kvbits::seq_keep(llama_seq_id seq_id) {
    kv_base->seq_keep(seq_id);
    kv_swa ->seq_keep(seq_id);

    for (uint32_t s = 0; s < seqs.size(); ++s) {
        if ((llama_seq_id) s != seq_id) {
            seqs[s].clear();
        }
    }
}

void llama_kv_cache_kvbits::seq_state_add(seq_state & state, llama_pos p0, llama_pos p1, llama_pos shift) const {
    std::map<llama_pos, uint32_t> coded;

    for (const auto & [pos, row] : state.coded) {
        llama_pos pos_new = pos;
        if (pos >= p0 && pos < p1) {
            pos_new = pos + shift;
        }

        if (pos_new < 0) {
            state.free_rows.insert(row);
            continue;
        }

        if (!coded.emplace(pos_new, row).second) {
            state.free_rows.insert(row);
        }
    }

    state.coded = std::move(coded);

    std::set<llama_pos> sinks_new;
    for (llama_pos pos : state.sinks) {
        if (pos >= p0 && pos < p1) {
            pos += shift;
        }
        if (pos >= 0) {
            sinks_new.insert(pos);
        }
    }
    state.sinks = std::move(sinks_new);
}

void llama_kv_cache_kvbits::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_base->seq_add(seq_id, p0, p1, shift);
    kv_swa ->seq_add(seq_id, p0, p1, shift);

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id < seqs.size()) {
        seq_state_add(seqs[seq_id], p0, p1, shift);
    }
}

void llama_kv_cache_kvbits::seq_state_div(seq_state & state, llama_pos p0, llama_pos p1, int d) const {
    std::map<llama_pos, uint32_t> coded;

    for (const auto & [pos, row] : state.coded) {
        llama_pos pos_new = pos;
        if (pos >= p0 && pos < p1) {
            pos_new = pos/d;
        }

        if (coded.count(pos_new) != 0) {
            state.free_rows.insert(row);
            continue;
        }

        coded[pos_new] = row;
    }

    state.coded = std::move(coded);

    std::set<llama_pos> sinks_new;
    for (llama_pos pos : state.sinks) {
        if (pos >= p0 && pos < p1) {
            pos /= d;
        }
        sinks_new.insert(pos);
    }
    state.sinks = std::move(sinks_new);
}

void llama_kv_cache_kvbits::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_base->seq_div(seq_id, p0, p1, d);
    kv_swa ->seq_div(seq_id, p0, p1, d);

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id < seqs.size()) {
        seq_state_div(seqs[seq_id], p0, p1, d);
    }
}

llama_pos llama_kv_cache_kvbits::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos res = kv_swa->seq_pos_min(seq_id);

    const auto update = [&res](llama_pos pos) {
        if (pos >= 0 && (res < 0 || pos < res)) {
            res = pos;
        }
    };

    update(kv_base->seq_pos_min(seq_id));
    if (!seqs[seq_id].coded.empty()) {
        update(seqs[seq_id].coded.begin()->first);
    }

    return res;
}

llama_pos llama_kv_cache_kvbits::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos res = kv_swa->seq_pos_max(seq_id);

    res = std::max(res, kv_base->seq_pos_max(seq_id));
    if (!seqs[seq_id].coded.empty()) {
        res = std::max(res, seqs[seq_id].coded.rbegin()->first);
    }

    return res;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_kvbits::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_base->memory_breakdown();
    for (const auto & buft_size : kv_swa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    for (const auto & buft_size : code_state->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    for (const auto & buft_size : codec_rot_bufs.memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

llama_memory_context_ptr llama_kv_cache_kvbits::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // first try simple split
    do {
        if (!unified) {
            // requires equal splits, so we skip the simple split
            break;
        }

        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_simple(n_ubatch);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto res = prepare_batch(std::move(ubatches));
        if (!llama_memory_status_is_fail(res->get_status())) {
            return res;
        }
    } while (false);

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, !unified, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto res = prepare_batch(std::move(ubatches));
        if (!llama_memory_status_is_fail(res->get_status())) {
            return res;
        }
    } while (false);

    return std::make_unique<llama_kv_cache_kvbits_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_kvbits::init_full() {
    return std::make_unique<llama_kv_cache_kvbits_context>(this);
}

llama_memory_context_ptr llama_kv_cache_kvbits::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_kvbits_context>(this, lctx, optimize);
}

bool llama_kv_cache_kvbits::get_can_shift() const {
    return kv_base->get_can_shift() && kv_swa->get_can_shift();
}

void llama_kv_cache_kvbits::state_write_codes(llama_io_write_i & io, llama_seq_id seq_id) const {
    const uint32_t magic   = KVBITS_STATE_MAGIC;
    const uint32_t version = KVBITS_STATE_VERSION;
    const uint32_t n_cells = code_state->get_n_cells();
    const uint32_t stride  = code_state->get_stride();
    const uint32_t n_write = seq_id >= 0 ? 1 : n_seq_max;

    io.write(&magic,   sizeof(magic));
    io.write(&version, sizeof(version));
    io.write(&n_cells, sizeof(n_cells));
    io.write(&stride,  sizeof(stride));
    io.write(&n_write, sizeof(n_write));

    if (io.layout_only()) {
        return;
    }

    for (uint32_t is = 0; is < n_write; ++is) {
        const llama_seq_id sid = seq_id >= 0 ? seq_id : (llama_seq_id) is;
        const auto & state = seqs[sid];

        const uint32_t n_sinks = state.sinks.size();
        const uint32_t n_coded = state.coded.size();
        const uint32_t n_free  = state.free_rows.size();

        io.write(&sid,            sizeof(sid));
        io.write(&n_sinks,        sizeof(n_sinks));
        io.write(&n_coded,        sizeof(n_coded));
        io.write(&state.next_row, sizeof(state.next_row));
        io.write(&n_free,         sizeof(n_free));

        for (const llama_pos pos : state.sinks) {
            io.write(&pos, sizeof(pos));
        }

        for (const uint32_t row : state.free_rows) {
            io.write(&row, sizeof(row));
        }

        for (const auto & [pos, row] : state.coded) {
            io.write(&pos, sizeof(pos));
            io.write(&row, sizeof(row));

            const int64_t row_global = code_state->row_index(sid, row);
            io.write_tensor(code_state->get_codes(), row_global*stride, stride);
        }
    }
}

void llama_kv_cache_kvbits::state_read_codes(llama_io_read_i & io, llama_seq_id seq_id) {
    uint32_t magic;
    uint32_t version;
    uint32_t n_cells;
    uint32_t stride;
    uint32_t n_read;

    io.read(&magic,   sizeof(magic));
    io.read(&version, sizeof(version));
    io.read(&n_cells, sizeof(n_cells));
    io.read(&stride,  sizeof(stride));
    io.read(&n_read,  sizeof(n_read));

    if (magic != KVBITS_STATE_MAGIC || version != KVBITS_STATE_VERSION) {
        throw std::runtime_error("kvbits state version mismatch");
    }
    if (n_cells != code_state->get_n_cells() || stride != code_state->get_stride()) {
        throw std::runtime_error("kvbits state geometry mismatch");
    }
    if (n_read != (seq_id >= 0 ? 1u : n_seq_max)) {
        throw std::runtime_error("kvbits state sequence count mismatch");
    }

    std::set<llama_seq_id> seqs_seen;

    for (uint32_t is = 0; is < n_read; ++is) {
        llama_seq_id sid_stored;
        uint32_t n_sinks;
        uint32_t n_coded;
        uint32_t next_row;
        uint32_t n_free;

        io.read(&sid_stored, sizeof(sid_stored));
        io.read(&n_sinks,    sizeof(n_sinks));
        io.read(&n_coded,    sizeof(n_coded));
        io.read(&next_row,   sizeof(next_row));
        io.read(&n_free,     sizeof(n_free));

        const llama_seq_id sid = seq_id >= 0 ? seq_id : sid_stored;
        if (sid < 0 || (uint32_t) sid >= seqs.size()) {
            throw std::runtime_error("kvbits state sequence id out of range");
        }
        if (!seqs_seen.insert(sid).second) {
            throw std::runtime_error("kvbits state duplicate sequence id");
        }
        if (n_sinks > sinks || n_coded > n_cells || n_free > n_cells || next_row > n_cells) {
            throw std::runtime_error("kvbits state metadata out of range");
        }

        auto & state = seqs[sid];
        state.clear();

        for (uint32_t i = 0; i < n_sinks; ++i) {
            llama_pos pos;
            io.read(&pos, sizeof(pos));
            if (pos < 0 || !state.sinks.insert(pos).second) {
                throw std::runtime_error("kvbits state sink position is invalid");
            }
        }

        for (uint32_t i = 0; i < n_free; ++i) {
            uint32_t row;
            io.read(&row, sizeof(row));
            if (row >= next_row || !state.free_rows.insert(row).second) {
                throw std::runtime_error("kvbits state free row out of range");
            }
        }

        state.next_row = next_row;

        std::set<uint32_t> rows_used;
        for (uint32_t i = 0; i < n_coded; ++i) {
            llama_pos pos;
            uint32_t row;

            io.read(&pos, sizeof(pos));
            io.read(&row, sizeof(row));

            if (pos < 0 || row >= next_row || state.coded.count(pos) != 0 ||
                state.sinks.count(pos) != 0 || state.free_rows.count(row) != 0 || !rows_used.insert(row).second) {
                throw std::runtime_error("kvbits state coded row is invalid");
            }

            state.coded[pos] = row;

            const int64_t row_global = code_state->row_index(sid, row);
            io.read_tensor(code_state->get_codes(), row_global*stride, stride);
        }

        if (state.free_rows.size() + state.coded.size() != next_row) {
            throw std::runtime_error("kvbits state code rows are inconsistent");
        }
    }
}

void llama_kv_cache_kvbits::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // compressed rows are part of partial checkpoints because speculative rollback must restore them
    kv_base->state_write(io, seq_id, flags);
    kv_swa ->state_write(io, seq_id, flags);
    state_write_codes(io, seq_id);
}

void llama_kv_cache_kvbits::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    seq_state_clear(seq_id);

    kv_base->state_read(io, seq_id, flags);
    kv_swa ->state_read(io, seq_id, flags);
    state_read_codes(io, seq_id);
}

llama_kv_cache * llama_kv_cache_kvbits::get_base() const {
    return kv_base.get();
}

llama_kv_cache * llama_kv_cache_kvbits::get_swa() const {
    return kv_swa.get();
}

llama_kvbits_code_state * llama_kv_cache_kvbits::get_code_state() const {
    return code_state.get();
}

uint32_t llama_kv_cache_kvbits::get_n_ubatch() const {
    return n_ubatch;
}

uint32_t llama_kv_cache_kvbits::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache_kvbits::get_flush_block() const {
    return flush_block;
}

//
// llama_kv_cache_kvbits_context
//

llama_kv_cache_kvbits_context::llama_kv_cache_kvbits_context(llama_memory_status status) : status(status) {}

llama_kv_cache_kvbits_context::llama_kv_cache_kvbits_context(
        llama_kv_cache_kvbits * kv) :
    ctx_base(kv->get_base()->init_full()),
    ctx_swa (kv->get_swa ()->init_full()),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())),
    kv(kv) {

    // larger copy/shift backlogs drain over multiple ubatches instead of growing the reserve graph
    const uint32_t n_encode = kvbits_encode_plan_cap(kv->get_n_seq_max(), kv->get_n_ubatch(), kv->n_ctx, kv->get_flush_block());

    reserve_plan.seqs.assign(n_encode, 0);
    reserve_plan.positions.assign(n_encode, 0);
    reserve_plan.src_rows.assign(n_encode, 0);
    reserve_plan.code_rows.assign(n_encode, 0);
    reserve_plan.dst_rows.assign(n_encode, 0);
}

llama_kv_cache_kvbits_context::llama_kv_cache_kvbits_context(
        llama_kv_cache_kvbits * kv,
        llama_context * lctx,
        bool optimize) :
    ctx_base(kv->get_base()->init_update(lctx, optimize)),
    ctx_swa (kv->get_swa ()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())),
    kv(kv) {
}

llama_kv_cache_kvbits_context::llama_kv_cache_kvbits_context(
        llama_kv_cache_kvbits * kv,
        slot_info_vec_t sinfos_base,
        slot_info_vec_t sinfos_swa,
        std::vector<llama_ubatch> ubatches,
        std::vector<llama_kvbits_encode_plan> plans) :
    ubatches(std::move(ubatches)),
    plans(std::move(plans)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_base(new llama_kv_cache_context(kv->get_base(), std::move(sinfos_base), this->ubatches)),
    ctx_swa (new llama_kv_cache_context(kv->get_swa (), std::move(sinfos_swa),  this->ubatches)),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())),
    kv(kv) {
    GGML_ASSERT(this->plans.size() == this->ubatches.size());
}

llama_kv_cache_kvbits_context:: ~llama_kv_cache_kvbits_context() = default;

bool llama_kv_cache_kvbits_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_base->next();
    ctx_swa ->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_kvbits_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    if (kv && i_next < plans.size() && !kv->commit_encode_plan(plans[i_next])) {
        return false;
    }

    bool res = true;

    res = res & ctx_base->apply();
    res = res & ctx_swa ->apply();

    if (kv && i_next < ubatches.size()) {
        kv->record_arrivals(kv->seqs, ubatches[i_next]);
    }

    return res;
}

llama_memory_status llama_kv_cache_kvbits_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_kvbits_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const llama_kv_cache_context * llama_kv_cache_kvbits_context::get_base() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_base.get());
}

const llama_kv_cache_context * llama_kv_cache_kvbits_context::get_swa()  const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_swa.get());
}

const llama_kvbits_encode_plan & llama_kv_cache_kvbits_context::get_encode_plan() const {
    if (!ubatches.empty()) {
        return plans[i_next];
    }

    return reserve_plan;
}

llama_kvbits_code_state * llama_kv_cache_kvbits_context::get_code_state() const {
    return kv->get_code_state();
}

llama_kv_cache_kvbits * llama_kv_cache_kvbits_context::get_kv() const {
    return kv;
}
