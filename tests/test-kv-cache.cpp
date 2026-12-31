#include "llama-batch.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-kvbits.h"
#include "llama-model.h"
#include "llama-vocab.h"
#include "llama-io.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void init_kvbits_model(llama_model & model, ggml_context * ctx, uint32_t sinks, uint32_t window, uint32_t flush_block,
        ggml_type ef_type = GGML_TYPE_F16, int64_t d = 4) {
    init_model(model, 1);

    auto & kvbits = model.hparams.kvbits;
    kvbits.r           = 16;
    kvbits.r_layer     = 8;
    kvbits.g           = 4;
    kvbits.levels      = 16;
    kvbits.sinks       = sinks;
    kvbits.window      = window;
    kvbits.flush_block = flush_block;
    kvbits.h_kv        = 1;
    kvbits.d           = d;
    kvbits.n_codec     = 1;
    kvbits.is_codec[0] = 1;
    kvbits.codec_layers.fill(-1);
    kvbits.codec_layers[0] = 0;

    model.hparams.n_embd_head_k_full = kvbits.d;
    model.hparams.n_embd_head_v_full = kvbits.d;
    model.hparams.n_head_arr.fill(kvbits.h_kv);
    model.hparams.n_head_kv_arr.fill(kvbits.h_kv);

    auto & src = model.layers[0].kvbits;
    src.ef      = ggml_new_tensor_2d(ctx, ef_type, kvbits.r_layer, 2*kvbits.h_kv*kvbits.d);
    src.ef_peak = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    src.var_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kvbits.r_layer);
    src.wk      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kvbits.r_layer, kvbits.d, kvbits.h_kv);
    src.wv      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kvbits.d, kvbits.r_layer, kvbits.h_kv);
    src.ck      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kvbits.d, kvbits.h_kv);
    src.cv      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kvbits.d, kvbits.h_kv);
    src.mu      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kvbits.d, kvbits.h_kv);
    model.kvbits_e_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kvbits.r);
}

static void kvbits_set_test_peaks(const llama_model & model) {
    const float one = 1.0f;
    for (const auto & layer : model.layers) {
        if (layer.kvbits.ef_peak) {
            ggml_backend_tensor_set(layer.kvbits.ef_peak, &one, 0, sizeof(one));
        }
    }
}

static std::vector<float> tensor_read_f32(const ggml_tensor * tensor) {
    std::vector<float> res(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, res.data(), 0, res.size()*sizeof(float));
    return res;
}

static void tensor_write_f32(ggml_tensor * tensor, const std::vector<float> & data) {
    GGML_ASSERT((size_t) ggml_nelements(tensor) == data.size());
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size()*sizeof(float));
}

static void make_test_hadamard(std::vector<float> & rot, int64_t n) {
    rot.assign(n*n, 0.0f);
    rot[0] = 1.0f/sqrtf((float) n);

    for (int64_t step = 1; step < n; step *= 2) {
        for (int64_t i = 0; i < step; ++i) {
            for (int64_t j = 0; j < step; ++j) {
                const float v = rot[i*n + j];
                rot[(i + step)*n + j]          =  v;
                rot[i*n + (j + step)]          =  v;
                rot[(i + step)*n + (j + step)] = -v;
            }
        }
    }
}

static void rotate_test_vec(std::vector<float> & x, const std::vector<float> & rot, int64_t n_rot) {
    GGML_ASSERT(x.size()%(size_t) n_rot == 0);
    const std::vector<float> src = x;
    for (size_t b = 0; b < x.size(); b += n_rot) {
        for (int64_t i = 0; i < n_rot; ++i) {
            float acc = 0.0f;
            for (int64_t j = 0; j < n_rot; ++j) {
                acc += rot[i*n_rot + j]*src[b + j];
            }
            x[b + i] = acc;
        }
    }
}

static bool kvbits_has_pos(const llama_kv_cells & cells, llama_seq_id seq_id, llama_pos pos) {
    const auto & sp = cells.seq_pos_get(seq_id);
    const auto it = sp.lower_bound({ pos, 0 });
    return it != sp.end() && it->first == pos;
}

class test_io_write_vector : public llama_io_write_i {
public:
    void write(const void * src, size_t size) override {
        const auto * p = static_cast<const uint8_t *>(src);
        data.insert(data.end(), p, p + size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t pos = data.size();
        data.resize(pos + size);
        ggml_backend_tensor_get(tensor, data.data() + pos, offset, size);
    }

    size_t n_bytes() override {
        return data.size();
    }

    std::vector<uint8_t> data;
};

class test_io_read_vector : public llama_io_read_i {
public:
    test_io_read_vector(const std::vector<uint8_t> & data) : data(data) {}

    void read(void * dst, size_t size) override {
        if (pos + size > data.size()) {
            throw std::runtime_error("unexpected end of test state");
        }
        std::memcpy(dst, data.data() + pos, size);
        pos += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (pos + size > data.size()) {
            throw std::runtime_error("unexpected end of test tensor state");
        }
        ggml_backend_tensor_set(tensor, data.data() + pos, offset, size);
        pos += size;
    }

    size_t n_bytes() override {
        return pos;
    }

private:
    const std::vector<uint8_t> & data;
    size_t pos = 0;
};

static void kvbits_feed(llama_kv_cache_kvbits & kv, llama_pos p0, uint32_t n, uint32_t n_ubatch, std::vector<int64_t> * dst_rows = nullptr,
        llama_seq_id seq_id = 0, llama_seq_id n_seq_max = 1, std::vector<llama_pos> * positions = nullptr) {
    llama_batch_ext batch(n, 1, 1, n_seq_max, &kv, 128, 1);
    for (uint32_t i = 0; i < n; ++i) {
        const llama_pos pos = p0 + (llama_pos) i;
        const int32_t idx = batch.add_token(seq_id);
        GGML_ASSERT(idx >= 0);
        GGML_ASSERT(batch.set_token_id(idx, 1));
        GGML_ASSERT(batch.set_token_pos(idx, &pos));
        GGML_ASSERT(batch.set_output(idx, true));
    }

    llama_vocab vocab;
    llama_batch_allocr balloc(1);
    GGML_ASSERT(balloc.init(batch, vocab, false));

    auto mctx = kv.init_batch(balloc, n_ubatch, false);
    GGML_ASSERT(!llama_memory_status_is_fail(mctx->get_status()));

    while (true) {
        if (dst_rows || positions) {
            const auto & plan = static_cast<llama_kv_cache_kvbits_context *>(mctx.get())->get_encode_plan();
            if (dst_rows) {
                dst_rows->insert(dst_rows->end(), plan.dst_rows.begin(), plan.dst_rows.end());
            }
            if (positions) {
                positions->insert(positions->end(), plan.positions.begin(), plan.positions.end());
            }
        }

        GGML_ASSERT(mctx->apply());
        if (!mctx->next()) {
            break;
        }
    }
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // cache views span the full stream range, including unused streams between active sequences
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, false, 32, 4, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        llama_kv_cache::slot_info sinfo = {};
        sinfo.s0 = 1;
        sinfo.s1 = 3;
        sinfo.strm = { 1, 3 };
        sinfo.idxs = { { 0 }, { 0 } };

        llama_kv_cache_context ctx(&kv, { sinfo }, { llama_ubatch{} });
        GGML_ASSERT(ctx.get_stream_base() == 1);
        GGML_ASSERT(ctx.get_stream_count() == 3);
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    // kvbits exact cells form a sparse sink/window/flush set. encoded rows can be reused without
    // purging the sinks or the current window
    {
        constexpr uint32_t sinks       = 2;
        constexpr uint32_t window      = 8;
        constexpr uint32_t flush_block = 4;
        constexpr uint32_t n_ubatch    = 4;

        ggml_context_ptr ctx_weights(ggml_init({ 1u << 20, nullptr, true }));

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
        init_kvbits_model(*model, ctx_weights.get(), sinks, window, flush_block, GGML_TYPE_F32);

        ggml_backend_buffer_ptr weights(ggml_backend_alloc_ctx_tensors_from_buft(ctx_weights.get(), ggml_backend_cpu_buffer_type()));
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_weights.get()); t; t = ggml_get_next_tensor(ctx_weights.get(), t)) {
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
        kvbits_set_test_peaks(*model);

        llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, false, true, 256, 1, n_ubatch, nullptr, nullptr, nullptr, nullptr);

        const uint32_t size_exact = kv.get_base()->get_size();
        GGML_ASSERT(size_exact == sinks + window + 2*flush_block + n_ubatch);

        std::vector<llama_pos> planned;
        std::set<int64_t> dst_rows;
        llama_vocab vocab;

        auto process = [&](llama_pos p0, uint32_t n) {
            llama_batch_ext batch(n, 1, 1, 1, &kv, 128, 1);
            for (uint32_t i = 0; i < n; ++i) {
                const llama_pos pos = p0 + (llama_pos) i;
                const int32_t idx = batch.add_token(0);
                GGML_ASSERT(idx >= 0);
                GGML_ASSERT(batch.set_token_id(idx, 1));
                GGML_ASSERT(batch.set_token_pos(idx, &pos));
                GGML_ASSERT(batch.set_output(idx, true));
            }

            llama_batch_allocr balloc(1);
            GGML_ASSERT(balloc.init(batch, vocab, false));

            auto mctx = kv.init_batch(balloc, n_ubatch, false);
            GGML_ASSERT(!llama_memory_status_is_fail(mctx->get_status()));

            uint32_t n_done = 0;
            while (true) {
                auto * kctx = static_cast<llama_kv_cache_kvbits_context *>(mctx.get());
                const auto & ubatch = kctx->get_ubatch();
                const auto plan = kctx->get_encode_plan();

                GGML_ASSERT(plan.size()%flush_block == 0);
                GGML_ASSERT(plan.seqs.size() == plan.size());
                GGML_ASSERT(plan.src_rows.size() == plan.size());
                GGML_ASSERT(plan.dst_rows.size() == plan.size());

                const llama_pos frontier = p0 + (llama_pos) n_done;
                for (size_t i = 0; i < plan.size(); ++i) {
                    const llama_pos pos = plan.positions[i];
                    const size_t i_all = planned.size() + i;

                    GGML_ASSERT(pos == (llama_pos) (sinks + i_all));
                    GGML_ASSERT(pos < frontier - (llama_pos) window);
                    GGML_ASSERT(pos >= 0 && pos < frontier);
                    GGML_ASSERT(plan.src_rows[i] >= 0 && plan.src_rows[i] < (int32_t) size_exact);
                    GGML_ASSERT(dst_rows.insert(plan.dst_rows[i]).second);
                }
                planned.insert(planned.end(), plan.positions.begin(), plan.positions.end());

                GGML_ASSERT(mctx->apply());

                n_done += ubatch.n_tokens;
                const llama_pos pos_max = p0 + (llama_pos) n_done - 1;
                const auto & cells = kv.get_base()->get_cells(0);
                const auto & sp = cells.seq_pos_get(0);

                for (llama_pos pos = 0; pos < (llama_pos) std::min<uint32_t>(sinks, n_done + p0); ++pos) {
                    GGML_ASSERT(kvbits_has_pos(cells, 0, pos));
                }

                const llama_pos pos_window = std::max<llama_pos>(0, pos_max + 1 - (llama_pos) window);
                for (llama_pos pos = pos_window; pos <= pos_max; ++pos) {
                    GGML_ASSERT(kvbits_has_pos(cells, 0, pos));
                }

                GGML_ASSERT(sp.size() <= size_exact);

                if (!mctx->next()) {
                    break;
                }
            }
        };

        process(0, 100);
        for (llama_pos pos = 100; pos < 140; ++pos) {
            process(pos, 1);
        }

        const auto & cells = kv.get_base()->get_cells(0);
        GGML_ASSERT(!planned.empty());
        GGML_ASSERT(cells.seq_pos_get(0).size() <= size_exact);
        GGML_ASSERT(kvbits_has_pos(cells, 0, 0));
        GGML_ASSERT(kvbits_has_pos(cells, 0, 1));
        GGML_ASSERT(kvbits_has_pos(cells, 0, 139));
    }

    // block-quantized transposed V cannot be gathered one scalar at a time by the encoder
    {
        ggml_context_ptr ctx_weights(ggml_init({ 1u << 20, nullptr, true }));

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
        init_kvbits_model(*model, ctx_weights.get(), 2, 8, 4);

        ggml_backend_buffer_ptr weights(ggml_backend_alloc_ctx_tensors_from_buft(ctx_weights.get(), ggml_backend_cpu_buffer_type()));
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_weights.get()); t; t = ggml_get_next_tensor(ctx_weights.get(), t)) {
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
        kvbits_set_test_peaks(*model);

        bool caught = false;
        try {
            llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_F16, GGML_TYPE_Q8_0,
                    true, false, false, true, 256, 1, 4, nullptr, nullptr, nullptr, nullptr);
        } catch (const std::runtime_error & err) {
            caught = std::string(err.what()).find("block-quantized transposed V cache") != std::string::npos;
        }
        GGML_ASSERT(caught);

        bool constructed = false;
        try {
            llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_F8_E4M3, GGML_TYPE_F8_E4M3,
                    false, false, false, true, 256, 1, 4, nullptr, nullptr, nullptr, nullptr);
            constructed = true;
        } catch (const std::runtime_error &) {
        }
        GGML_ASSERT(constructed);
    }

    // quantized-cache Hadamard rotations are folded into the codec constants once at memory construction
    {
        constexpr int64_t d = 128;

        ggml_context_ptr ctx_weights(ggml_init({ 4u << 20, nullptr, true }));

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
        init_kvbits_model(*model, ctx_weights.get(), 2, 8, 4, GGML_TYPE_F32, d);

        ggml_backend_buffer_ptr weights(ggml_backend_alloc_ctx_tensors_from_buft(ctx_weights.get(), ggml_backend_cpu_buffer_type()));
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_weights.get()); t; t = ggml_get_next_tensor(ctx_weights.get(), t)) {
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }

        uint64_t rng = 1234567;
        auto frand = [&]() {
            rng = rng*6364136223846793005ULL + 1442695040888963407ULL;
            return (float) ((rng >> 33) & 0xffffff)/(float) 0x800000 - 1.0f;
        };
        auto fill_random = [&](ggml_tensor * tensor, float scale) {
            std::vector<float> data(ggml_nelements(tensor));
            for (auto & v : data) {
                v = scale*frand();
            }
            tensor_write_f32(tensor, data);
        };

        auto & kb = model->layers[0].kvbits;
        fill_random(kb.wk, 0.08f);
        fill_random(kb.wv, 0.08f);
        fill_random(kb.ck, 0.04f);
        fill_random(kb.cv, 0.04f);
        fill_random(kb.mu, 0.04f);
        kvbits_set_test_peaks(*model);

        llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                false, false, false, true, 256, 1, 4, nullptr, nullptr, nullptr, nullptr);

        GGML_ASSERT(kv.get_wk_rot(0) && kv.get_wv_rot(0) && kv.get_ck_rot(0) && kv.get_cv_rot(0) && kv.get_mu_rot(0));

        std::vector<float> rot_k;
        std::vector<float> rot_v;
        make_test_hadamard(rot_k, 128);
        make_test_hadamard(rot_v, 64);

        const auto wk  = tensor_read_f32(kb.wk);
        const auto wv  = tensor_read_f32(kb.wv);
        const auto ck  = tensor_read_f32(kb.ck);
        const auto cv  = tensor_read_f32(kb.cv);
        const auto mu  = tensor_read_f32(kb.mu);
        const auto wkr = tensor_read_f32(kv.get_wk_rot(0));
        const auto wvr = tensor_read_f32(kv.get_wv_rot(0));
        const auto ckr = tensor_read_f32(kv.get_ck_rot(0));
        const auto cvr = tensor_read_f32(kv.get_cv_rot(0));
        const auto mur = tensor_read_f32(kv.get_mu_rot(0));

        const int64_t r_layer = kb.wk->ne[0];
        std::vector<float> q(d), z(r_layer);
        for (auto & v : q) v = 0.3f*frand();
        for (auto & v : z) v = 0.3f*frand();

        auto qr = q;
        rotate_test_vec(qr, rot_k, 128);

        auto dot_wk = [&](const std::vector<float> & qv, const std::vector<float> & w) {
            float acc = 0.0f;
            for (int64_t i = 0; i < d; ++i) {
                for (int64_t r = 0; r < r_layer; ++r) {
                    acc += qv[i]*w[r + r_layer*i]*z[r];
                }
            }
            return acc;
        };
        GGML_ASSERT(fabsf(dot_wk(q, wk) - dot_wk(qr, wkr)) < 2e-5f);

        auto dot_vec = [&](const std::vector<float> & qv, const std::vector<float> & x) {
            float acc = 0.0f;
            for (int64_t i = 0; i < d; ++i) {
                acc += qv[i]*x[i];
            }
            return acc;
        };
        GGML_ASSERT(fabsf(dot_vec(q, ck) - dot_vec(qr, ckr)) < 2e-5f);
        GGML_ASSERT(fabsf(dot_vec(q, mu) - dot_vec(qr, mur)) < 2e-5f);

        std::vector<float> y0(d, 0.0f);
        std::vector<float> y1(d, 0.0f);
        for (int64_t i = 0; i < d; ++i) {
            for (int64_t r = 0; r < r_layer; ++r) {
                y0[i] += z[r]*wv[i + d*r];
                y1[i] += z[r]*wvr[i + d*r];
            }
        }
        rotate_test_vec(y0, rot_v, 64);
        float max_diff = 0.0f;
        for (int64_t i = 0; i < d; ++i) {
            max_diff = std::max(max_diff, fabsf(y0[i] - y1[i]));
        }
        GGML_ASSERT(max_diff < 2e-5f);

        auto cvr_dot = cv;
        rotate_test_vec(cvr_dot, rot_v, 64);
        max_diff = 0.0f;
        for (int64_t i = 0; i < d; ++i) {
            max_diff = std::max(max_diff, fabsf(cvr_dot[i] - cvr[i]));
        }
        GGML_ASSERT(max_diff < 2e-5f);
    }

    // kvbits encode plans and exact rows stay independent across sequences, in unified and per-sequence streams
    {
        constexpr uint32_t sinks       = 2;
        constexpr uint32_t window      = 8;
        constexpr uint32_t flush_block = 4;
        constexpr uint32_t n_ubatch    = 4;
        constexpr uint32_t n_pos       = 96;

        auto test_multi = [&](bool unified, bool interleaved, bool adversarial = false) {
            ggml_context_ptr ctx_weights(ggml_init({ 1u << 20, nullptr, true }));

            std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
            init_kvbits_model(*model, ctx_weights.get(), sinks, window, flush_block);

            ggml_backend_buffer_ptr weights(ggml_backend_alloc_ctx_tensors_from_buft(ctx_weights.get(), ggml_backend_cpu_buffer_type()));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_weights.get()); t; t = ggml_get_next_tensor(ctx_weights.get(), t)) {
                ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
            }
            kvbits_set_test_peaks(*model);

            llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, false, unified, 256, 2, n_ubatch, nullptr, nullptr, nullptr, nullptr);

            auto rctx = kv.init_full();
            const size_t reserve_plan_size = static_cast<llama_kv_cache_kvbits_context *>(rctx.get())->get_encode_plan().size();
            GGML_ASSERT(reserve_plan_size == 2*GGML_PAD(n_ubatch, flush_block));

            const uint32_t exact_seq = sinks + window + 2*flush_block;
            const uint32_t size_exact = kv.get_base()->get_size();
            GGML_ASSERT(size_exact == (unified ? 2*exact_seq + n_ubatch : exact_seq + n_ubatch));

            llama_batch_ext batch(2*n_pos, 1, 1, 2, &kv, 128, 1);
            auto add_token = [&](llama_seq_id seq_id, llama_pos pos) {
                const int32_t idx = batch.add_token(seq_id);
                GGML_ASSERT(idx >= 0);
                GGML_ASSERT(batch.set_token_id(idx, 1));
                GGML_ASSERT(batch.set_token_pos(idx, &pos));
                GGML_ASSERT(batch.set_output(idx, true));
            };

            if (adversarial) {
                for (uint32_t pos = 0; pos < 32; ++pos) {
                    add_token(0, (llama_pos) pos);
                    add_token(1, (llama_pos) pos);
                }
                for (uint32_t pos = 32; pos < 64; ++pos) {
                    add_token(0, (llama_pos) pos);
                }
                for (uint32_t pos = 32; pos < 64; ++pos) {
                    add_token(1, (llama_pos) pos);
                }
                for (uint32_t pos = 64; pos < n_pos; ++pos) {
                    add_token(0, (llama_pos) pos);
                    add_token(1, (llama_pos) pos);
                }
            } else if (interleaved) {
                for (uint32_t pos = 0; pos < n_pos; ++pos) {
                    add_token(0, (llama_pos) pos);
                    add_token(1, (llama_pos) pos);
                }
            } else {
                for (llama_seq_id seq_id = 0; seq_id < 2; ++seq_id) {
                    for (uint32_t pos = 0; pos < n_pos; ++pos) {
                        add_token(seq_id, (llama_pos) pos);
                    }
                }
            }

            llama_vocab vocab;
            llama_batch_allocr balloc(1);
            GGML_ASSERT(balloc.init(batch, vocab, false));

            auto mctx = kv.init_batch(balloc, n_ubatch, false);
            GGML_ASSERT(!llama_memory_status_is_fail(mctx->get_status()));

            std::array<uint32_t, 2> n_done = { 0, 0 };
            std::array<std::vector<llama_pos>, 2> planned;
            std::set<int64_t> dst_rows;
            size_t max_plan = 0;

            while (true) {
                auto * kctx = static_cast<llama_kv_cache_kvbits_context *>(mctx.get());
                const auto & ubatch = kctx->get_ubatch();
                const auto plan = kctx->get_encode_plan();

                GGML_ASSERT(plan.size()%flush_block == 0);
                GGML_ASSERT(plan.size() <= reserve_plan_size);
                max_plan = std::max(max_plan, plan.size());

                std::array<size_t, 2> offsets = { planned[0].size(), planned[1].size() };
                for (size_t i = 0; i < plan.size(); ++i) {
                    const llama_seq_id seq_id = plan.seqs[i];
                    const llama_pos pos = plan.positions[i];

                    GGML_ASSERT(seq_id == 0 || seq_id == 1);
                    GGML_ASSERT(pos == (llama_pos) (sinks + offsets[seq_id]++));
                    GGML_ASSERT(pos < (llama_pos) n_done[seq_id] - (llama_pos) window);

                    const uint32_t strm = kv.get_base()->get_stream(seq_id);
                    GGML_ASSERT(plan.src_rows[i] >= (int32_t) (strm*size_exact));
                    GGML_ASSERT(plan.src_rows[i] <  (int32_t) ((strm + 1)*size_exact));
                    GGML_ASSERT(dst_rows.insert(plan.dst_rows[i]).second);

                    planned[seq_id].push_back(pos);
                }

                GGML_ASSERT(mctx->apply());

                for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                    for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
                        const llama_seq_id seq_id = ubatch.seq_id[i][s];
                        GGML_ASSERT(seq_id == 0 || seq_id == 1);
                        ++n_done[seq_id];
                    }
                }

                for (llama_seq_id seq_id = 0; seq_id < 2; ++seq_id) {
                    if (n_done[seq_id] == 0) {
                        continue;
                    }

                    const auto & seq_cells = kv.get_base()->get_cells(seq_id);
                    for (uint32_t pos = 0; pos < sinks; ++pos) {
                        GGML_ASSERT(kvbits_has_pos(seq_cells, seq_id, (llama_pos) pos));
                    }

                    const llama_pos pos_max = (llama_pos) n_done[seq_id] - 1;
                    const llama_pos pos_window = std::max<llama_pos>(0, pos_max + 1 - (llama_pos) window);
                    for (llama_pos pos = pos_window; pos <= pos_max; ++pos) {
                        GGML_ASSERT(kvbits_has_pos(seq_cells, seq_id, pos));
                    }
                }

                if (!mctx->next()) {
                    break;
                }
            }

            GGML_ASSERT(!planned[0].empty());
            GGML_ASSERT(!planned[1].empty());
            GGML_ASSERT(n_done[0] == n_pos);
            GGML_ASSERT(n_done[1] == n_pos);

            if (adversarial) {
                GGML_ASSERT(max_plan > GGML_PAD(n_ubatch, flush_block));
                GGML_ASSERT(max_plan <= 2*GGML_PAD(n_ubatch, flush_block));
            }
        };

        test_multi(true,  true);
        test_multi(false, false);
        test_multi(true,  false, true);
    }

    // rollback frees coded rows for reuse, and sequence copies retain the metadata needed for eviction
    {
        constexpr uint32_t sinks       = 2;
        constexpr uint32_t window      = 8;
        constexpr uint32_t flush_block = 4;
        constexpr uint32_t n_ubatch    = 4;

        auto make_model = [&](ggml_context * ctx) {
            std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
            init_kvbits_model(*model, ctx, sinks, window, flush_block);
            return model;
        };

        auto alloc_weights = [&](ggml_context * ctx, const llama_model & model) {
            ggml_backend_buffer_ptr weights(ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type()));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
            }
            kvbits_set_test_peaks(model);
            return weights;
        };

        {
            ggml_context_ptr ctx_weights(ggml_init({ 1u << 20, nullptr, true }));
            auto model = make_model(ctx_weights.get());
            auto weights = alloc_weights(ctx_weights.get(), *model);

            llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, false, true, 32, 1, n_ubatch, nullptr, nullptr, nullptr, nullptr);

            kvbits_feed(kv, 0, 32, n_ubatch);
            for (uint32_t i = 0; i < 10; ++i) {
                GGML_ASSERT(kv.seq_rm(0, 16, -1));
                kvbits_feed(kv, 16, 16, n_ubatch);
            }

            const auto & cells = kv.get_base()->get_cells(0);
            GGML_ASSERT(kvbits_has_pos(cells, 0, 0));
            GGML_ASSERT(kvbits_has_pos(cells, 0, 1));
            GGML_ASSERT(kvbits_has_pos(cells, 0, 31));
        }

        for (const bool unified : { true, false }) {
            ggml_context_ptr ctx_weights(ggml_init({ 1u << 20, nullptr, true }));
            auto model = make_model(ctx_weights.get());
            auto weights = alloc_weights(ctx_weights.get(), *model);

            llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, false, unified, 256, 2, n_ubatch, nullptr, nullptr, nullptr, nullptr);

            kvbits_feed(kv, 0, 100, n_ubatch, nullptr, 0, 2);
            kv.seq_cp(0, 1, 0, -1);
            GGML_ASSERT(kv.seq_rm(0, 0, -1));
            kvbits_feed(kv, 100, 40, n_ubatch, nullptr, 1, 2);

            const auto & cells = kv.get_base()->get_cells(1);
            GGML_ASSERT(kvbits_has_pos(cells, 1, 0));
            GGML_ASSERT(kvbits_has_pos(cells, 1, 1));
            GGML_ASSERT(kvbits_has_pos(cells, 1, 139));
        }

        {
            ggml_context_ptr ctx_weights(ggml_init({ 1u << 20, nullptr, true }));
            auto model = make_model(ctx_weights.get());
            auto weights = alloc_weights(ctx_weights.get(), *model);

            llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, false, true, 256, 1, n_ubatch, nullptr, nullptr, nullptr, nullptr);

            kvbits_feed(kv, 0, 100, n_ubatch);
            kv.seq_add(0, 50, -1, 100);
            kvbits_feed(kv, 200, 40, n_ubatch);

            const auto & cells = kv.get_base()->get_cells(0);
            GGML_ASSERT(kvbits_has_pos(cells, 0, 0));
            GGML_ASSERT(kvbits_has_pos(cells, 0, 1));
            GGML_ASSERT(kvbits_has_pos(cells, 0, 239));

            kv.seq_div(0, 50, -1, 2);
        }

        // encode blocks do not span position gaps
        {
            ggml_context_ptr ctx_weights(ggml_init({ 1u << 20, nullptr, true }));
            auto model = make_model(ctx_weights.get());
            auto weights = alloc_weights(ctx_weights.get(), *model);

            llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, false, true, 256, 1, n_ubatch, nullptr, nullptr, nullptr, nullptr);

            std::vector<llama_pos> encoded;
            kvbits_feed(kv, 0, 16, n_ubatch, nullptr, 0, 1, &encoded);
            kv.seq_add(0, 8, -1, 4);
            kvbits_feed(kv, 20, 32, n_ubatch, nullptr, 0, 1, &encoded);

            GGML_ASSERT(encoded.size() >= 4*flush_block);
            GGML_ASSERT(encoded.size()%flush_block == 0);
            for (size_t i = 0; i < encoded.size(); i += flush_block) {
                for (size_t j = 1; j < flush_block; ++j) {
                    GGML_ASSERT(encoded[i + j] == encoded[i] + (llama_pos) j);
                }
            }
            GGML_ASSERT(std::find(encoded.begin(), encoded.end(),  6) == encoded.end());
            GGML_ASSERT(std::find(encoded.begin(), encoded.end(),  7) == encoded.end());
            GGML_ASSERT(std::find(encoded.begin(), encoded.end(), 12) != encoded.end());
        }

        // merged copy/shift backlogs are capped at the reserve-plan width and drain later
        {
            ggml_context_ptr ctx_weights(ggml_init({ 1u << 20, nullptr, true }));
            auto model = make_model(ctx_weights.get());
            auto weights = alloc_weights(ctx_weights.get(), *model);

            llama_kv_cache_kvbits kv(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, false, true, 256, 2, n_ubatch, nullptr, nullptr, nullptr, nullptr);

            kvbits_feed(kv, 0, 96, n_ubatch, nullptr, 0, 2);
            kvbits_feed(kv, 0, 96, n_ubatch, nullptr, 1, 2);
            kv.seq_add(1, 0, -1, 100);
            kv.seq_cp(0, 1, 0, 96);

            std::vector<int64_t> dst_rows;
            kvbits_feed(kv, 196, 1, n_ubatch, &dst_rows, 1, 2);
            GGML_ASSERT(dst_rows.size() == 2*GGML_PAD(n_ubatch, flush_block));
        }
    }

    // kvbits state save/load restores exact positions, coded rows, and enough metadata to continue eviction
    {
        constexpr uint32_t sinks       = 2;
        constexpr uint32_t window      = 8;
        constexpr uint32_t flush_block = 4;
        constexpr uint32_t n_ubatch    = 4;

        ggml_context_ptr ctx_weights(ggml_init({ 1u << 20, nullptr, true }));

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
        init_kvbits_model(*model, ctx_weights.get(), sinks, window, flush_block);

        ggml_backend_buffer_ptr weights(ggml_backend_alloc_ctx_tensors_from_buft(ctx_weights.get(), ggml_backend_cpu_buffer_type()));
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_weights.get()); t; t = ggml_get_next_tensor(ctx_weights.get(), t)) {
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
        kvbits_set_test_peaks(*model);

        llama_kv_cache_kvbits kv_src(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, false, true, 256, 1, n_ubatch, nullptr, nullptr, nullptr, nullptr);
        llama_kv_cache_kvbits kv_dst(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, false, true, 256, 1, n_ubatch, nullptr, nullptr, nullptr, nullptr);

        std::vector<int64_t> dst_rows;
        kvbits_feed(kv_src, 0, 100, n_ubatch, &dst_rows);
        GGML_ASSERT(!dst_rows.empty());

        ggml_tensor * codes_src = kv_src.get_code_state()->get_codes();
        std::vector<uint8_t> pattern(ggml_nbytes(codes_src));
        for (size_t i = 0; i < pattern.size(); ++i) {
            pattern[i] = (uint8_t) (i*31 + 7);
        }
        ggml_backend_tensor_set(codes_src, pattern.data(), 0, pattern.size());

        test_io_write_vector writer;
        kv_src.state_write(writer, -1, 0);

        test_io_read_vector reader(writer.data);
        kv_dst.state_read(reader, -1, 0);
        GGML_ASSERT(reader.n_bytes() == writer.data.size());

        auto positions = [](const llama_kv_cache_kvbits & kv) {
            std::set<llama_pos> res;
            for (const auto & [pos, cell] : kv.get_base()->get_cells(0).seq_pos_get(0)) {
                GGML_UNUSED(cell);
                res.insert(pos);
            }
            return res;
        };
        GGML_ASSERT(positions(kv_src) == positions(kv_dst));

        const uint32_t stride = kv_src.get_code_state()->get_stride();
        std::vector<uint8_t> row_src(stride);
        std::vector<uint8_t> row_dst(stride);
        std::set<int64_t> rows_unique(dst_rows.begin(), dst_rows.end());
        for (const int64_t row : rows_unique) {
            ggml_backend_tensor_get(kv_src.get_code_state()->get_codes(), row_src.data(), row*stride, stride);
            ggml_backend_tensor_get(kv_dst.get_code_state()->get_codes(), row_dst.data(), row*stride, stride);
            GGML_ASSERT(row_src == row_dst);
        }

        kvbits_feed(kv_dst, 100, 40, n_ubatch);

        const auto & cells = kv_dst.get_base()->get_cells(0);
        GGML_ASSERT(kvbits_has_pos(cells, 0, 0));
        GGML_ASSERT(kvbits_has_pos(cells, 0, 1));
        GGML_ASSERT(kvbits_has_pos(cells, 0, 139));
        GGML_ASSERT(cells.seq_pos_get(0).size() <= kv_dst.get_base()->get_size());

        // partial checkpoints still carry the compressed rows needed for speculative rollback
        llama_kv_cache_kvbits kv_partial(*model, false, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, false, true, 256, 1, n_ubatch, nullptr, nullptr, nullptr, nullptr);

        test_io_write_vector writer_partial;
        kv_src.state_write(writer_partial, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

        test_io_read_vector reader_partial(writer_partial.data);
        kv_partial.state_read(reader_partial, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        GGML_ASSERT(reader_partial.n_bytes() == writer_partial.data.size());

        for (const int64_t row : rows_unique) {
            ggml_backend_tensor_get(kv_src.get_code_state()->get_codes(), row_src.data(), row*stride, stride);
            ggml_backend_tensor_get(kv_partial.get_code_state()->get_codes(), row_dst.data(), row*stride, stride);
            GGML_ASSERT(row_src == row_dst);
        }
    }

    llama_backend_free();
    return 0;
}
