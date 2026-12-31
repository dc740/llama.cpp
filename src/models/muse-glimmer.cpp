#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache-kvbits.h"

#include <algorithm>

static const llm_tensor muse_glimmer_kvbits_layer_tensors[] = {
    LLM_TENSOR_KVBITS_WK,
    LLM_TENSOR_KVBITS_WK_PEAK,
    LLM_TENSOR_KVBITS_WV,
    LLM_TENSOR_KVBITS_WV_PEAK,
    LLM_TENSOR_KVBITS_CK,
    LLM_TENSOR_KVBITS_CV,
    LLM_TENSOR_KVBITS_MU,
    LLM_TENSOR_KVBITS_EF,
    LLM_TENSOR_KVBITS_EF_PEAK,
    LLM_TENSOR_KVBITS_ENC_BIAS,
    LLM_TENSOR_KVBITS_BYTE_IDX,
    LLM_TENSOR_KVBITS_VAR_IDX,
    LLM_TENSOR_KVBITS_S2,
};

static bool muse_glimmer_kvbits_layer_present(const llama_model_loader & ml, const LLM_TN & tn, int il) {
    for (const llm_tensor tensor : muse_glimmer_kvbits_layer_tensors) {
        if (ml.get_tensor_meta(tn(tensor, il).str().c_str()) != nullptr) {
            return true;
        }
    }

    return false;
}

static bool muse_glimmer_kvbits_tensor_present(const llama_model_loader & ml, const LLM_TN & tn, int n_layer) {
    if (ml.get_tensor_meta(tn(LLM_TENSOR_KVBITS_E_BIAS).str().c_str()) != nullptr ||
        ml.get_tensor_meta(tn(LLM_TENSOR_KVBITS_CODEC_LAYERS).str().c_str()) != nullptr) {
        return true;
    }

    for (int il = 0; il < n_layer; ++il) {
        if (muse_glimmer_kvbits_layer_present(ml, tn, il)) {
            return true;
        }
    }

    return false;
}

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    const LLM_TN tn(arch);
    if (muse_glimmer_kvbits_tensor_present(ml, tn, hparams.n_layer())) {
        auto & kvbits = hparams.kvbits;
        const LLM_KV kv(arch);

        std::string missing;
        const auto read_u32 = [&](llm_kv kid, uint32_t & value) {
            if (!ml.get_key(kid, value, false)) {
                if (!missing.empty()) {
                    missing += ", ";
                }
                missing += kv(kid);
            }
        };

        read_u32(LLM_KV_KVBITS_R,           kvbits.r);
        read_u32(LLM_KV_KVBITS_R_LAYER,     kvbits.r_layer);
        read_u32(LLM_KV_KVBITS_G,           kvbits.g);
        read_u32(LLM_KV_KVBITS_LEVELS,      kvbits.levels);
        read_u32(LLM_KV_KVBITS_SINKS,       kvbits.sinks);
        read_u32(LLM_KV_KVBITS_WINDOW,      kvbits.window);
        read_u32(LLM_KV_KVBITS_FLUSH_BLOCK, kvbits.flush_block);
        read_u32(LLM_KV_KVBITS_H_KV,        kvbits.h_kv);
        read_u32(LLM_KV_KVBITS_D,           kvbits.d);

        std::vector<int32_t> tensor_codec_layers;
        std::bitset<LLAMA_MAX_LAYERS> tensor_seen;
        for (int32_t il = 0; il < (int32_t) hparams.n_layer(); ++il) {
            if (muse_glimmer_kvbits_layer_present(ml, tn, il)) {
                tensor_seen[il] = true;
                tensor_codec_layers.push_back(il);
            }
        }

        std::vector<int32_t> metadata_codec_layers;
        const bool has_metadata_codec_layers = ml.get_arr(LLM_KV_KVBITS_CODEC_LAYERS, metadata_codec_layers, false);

        std::vector<int32_t> codec_layers;
        if (has_metadata_codec_layers) {
            std::bitset<LLAMA_MAX_LAYERS> metadata_seen;
            for (const int32_t il : metadata_codec_layers) {
                if (il < 0 || il >= (int32_t) hparams.n_layer()) {
                    throw std::runtime_error(format("invalid kvbits codec layer %d for %u layers", il, hparams.n_layer()));
                }
                if (metadata_seen[il]) {
                    throw std::runtime_error(format("invalid kvbits metadata: duplicate codec layer %d", il));
                }
                metadata_seen[il] = true;
            }
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                if (metadata_seen[il] != tensor_seen[il]) {
                    throw std::runtime_error(format("invalid kvbits metadata: codec layer list does not match codec tensors at layer %u", il));
                }
            }
            codec_layers = metadata_codec_layers;
        } else {
            // The exporter writes the layer list as a tensor; infer it from tensor presence.
            codec_layers = tensor_codec_layers;
        }

        if (!missing.empty()) {
            throw std::runtime_error(format("kvbits tensors present but metadata missing: %s", missing.c_str()));
        }

        if (kvbits.r == 0 || kvbits.r_layer == 0 || kvbits.g == 0 || kvbits.levels == 0 ||
            kvbits.sinks == 0 || kvbits.window == 0 || kvbits.flush_block == 0 ||
            kvbits.h_kv == 0 || kvbits.d == 0) {
            throw std::runtime_error("invalid kvbits metadata: dimensions and codec parameters must be non-zero");
        }
        if (kvbits.r % 2 != 0 || kvbits.r_layer % 2 != 0) {
            throw std::runtime_error(format("invalid kvbits metadata: r and r_layer must be even, got %u and %u", kvbits.r, kvbits.r_layer));
        }
        if (kvbits.levels < 2 || kvbits.levels > 16 || kvbits.levels % 2 != 0) {
            throw std::runtime_error(format("invalid kvbits metadata: levels must be even and in [2, 16], got %u", kvbits.levels));
        }
        if (kvbits.h_kv != hparams.n_head_kv() || kvbits.d != hparams.n_embd_head_k() || kvbits.d != hparams.n_embd_head_v()) {
            throw std::runtime_error(format("invalid kvbits metadata: kvbits h_kv=%u, d=%u do not match model h_kv=%u, d_k=%u, d_v=%u",
                        kvbits.h_kv, kvbits.d, hparams.n_head_kv(), hparams.n_embd_head_k(), hparams.n_embd_head_v()));
        }
        if (codec_layers.empty()) {
            throw std::runtime_error("invalid kvbits metadata: codec layer list is empty");
        }

        for (const int32_t il : codec_layers) {
            if (il < 0 || il >= (int32_t) hparams.n_layer()) {
                throw std::runtime_error(format("invalid kvbits codec layer %d for %u layers", il, hparams.n_layer()));
            }
            if (kvbits.is_codec[il]) {
                throw std::runtime_error(format("invalid kvbits metadata: duplicate codec layer %d", il));
            }
            if (hparams.is_swa(il)) {
                throw std::runtime_error(format("invalid kvbits metadata: codec layer %d is a sliding-window layer", il));
            }
            kvbits.is_codec[il] = true;
        }

        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            if (!hparams.is_swa(il) && !kvbits.is_codec[il]) {
                throw std::runtime_error(format("invalid kvbits metadata: full-attention layer %u is not a codec layer", il));
            }
        }

        kvbits.n_codec = codec_layers.size();
        std::fill(kvbits.codec_layers.begin(), kvbits.codec_layers.end(), -1);
        for (size_t i = 0; i < codec_layers.size(); ++i) {
            kvbits.codec_layers[i] = codec_layers[i];
        }

        LLAMA_LOG_INFO("%s: kvbits: %u codec layers, r=%u, r_layer=%u, h_kv=%u, d=%u\n",
                __func__, kvbits.n_codec, kvbits.r, kvbits.r_layer, kvbits.h_kv, kvbits.d);
    }

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    const auto create_kvbits_tensor = [&](const LLM_TN_IMPL & tensor_name, const std::initializer_list<int64_t> & ne, ggml_type type) {
        ggml_tensor * tensor = create_tensor(tensor_name, ne, TENSOR_NOT_REQUIRED);
        const std::string name = tensor_name.str();
        if (tensor == nullptr) {
            throw std::runtime_error(format("missing kvbits tensor '%s'", name.c_str()));
        }
        if (tensor->type != type) {
            throw std::runtime_error(format("kvbits tensor '%s' has type %s, expected %s",
                        name.c_str(), ggml_type_name(tensor->type), ggml_type_name(type)));
        }
        return tensor;
    };

    const auto log_kvbits_tensor = [](const ggml_tensor * tensor) {
        LLAMA_LOG_INFO("kvbits tensor %-24s %-4s %s\n", ggml_get_name(tensor),
                ggml_type_name(tensor->type), llama_format_tensor_shape(tensor).c_str());
    };

    const auto & kvbits = hparams.kvbits;
    const bool has_kvbits = kvbits.n_codec > 0;
    if (has_kvbits) {
        kvbits_e_bias       = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_E_BIAS),       {(int64_t) kvbits.r},       GGML_TYPE_F32);
        kvbits_codec_layers = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_CODEC_LAYERS), {(int64_t) kvbits.n_codec}, GGML_TYPE_I32);

        log_kvbits_tensor(kvbits_e_bias);
        log_kvbits_tensor(kvbits_codec_layers);
    }

    bool logged_kvbits_layer = false;
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections.
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor`.
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // Attention output gate: sigmoid(gate) * attn_out before o_proj (same as afmoe).
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (unlike afmoe, no MoE branches).
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);

        if (has_kvbits && kvbits.is_codec[i]) {
            const int64_t d       = kvbits.d;
            const int64_t h_kv    = kvbits.h_kv;
            const int64_t r_layer = kvbits.r_layer;

            layer.kvbits.wk       = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_WK,       i), {r_layer, d, h_kv},           GGML_TYPE_F16);
            layer.kvbits.wk_peak  = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_WK_PEAK,  i), {h_kv},                       GGML_TYPE_F32);
            layer.kvbits.wv       = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_WV,       i), {d, r_layer, h_kv},           GGML_TYPE_F16);
            layer.kvbits.wv_peak  = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_WV_PEAK,  i), {h_kv},                       GGML_TYPE_F32);
            layer.kvbits.ck       = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_CK,       i), {d, h_kv},                    GGML_TYPE_F32);
            layer.kvbits.cv       = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_CV,       i), {d, h_kv},                    GGML_TYPE_F32);
            layer.kvbits.mu       = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_MU,       i), {d, h_kv},                    GGML_TYPE_F32);

            layer.kvbits.ef = create_tensor(tn(LLM_TENSOR_KVBITS_EF, i), {r_layer, 2*h_kv*d}, TENSOR_NOT_REQUIRED);
            if (layer.kvbits.ef == nullptr) {
                throw std::runtime_error(format("missing kvbits tensor '%s'", tn(LLM_TENSOR_KVBITS_EF, i).str().c_str()));
            }
            if (layer.kvbits.ef->type != GGML_TYPE_F16 && layer.kvbits.ef->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("kvbits tensor '%s' has type %s, expected f16 or f32",
                        tn(LLM_TENSOR_KVBITS_EF, i).str().c_str(), ggml_type_name(layer.kvbits.ef->type)));
            }

            layer.kvbits.ef_peak  = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_EF_PEAK,  i), {1},                          GGML_TYPE_F32);
            layer.kvbits.enc_bias = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_ENC_BIAS, i), {r_layer},                    GGML_TYPE_F32);
            layer.kvbits.byte_idx = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_BYTE_IDX, i), {r_layer/2},                  GGML_TYPE_I32);
            layer.kvbits.var_idx  = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_VAR_IDX,  i), {r_layer},                    GGML_TYPE_I32);
            layer.kvbits.s2       = create_kvbits_tensor(tn(LLM_TENSOR_KVBITS_S2,       i), {1},                          GGML_TYPE_I32);

            if (!logged_kvbits_layer) {
                log_kvbits_tensor(layer.kvbits.wk);
                log_kvbits_tensor(layer.kvbits.wk_peak);
                log_kvbits_tensor(layer.kvbits.wv);
                log_kvbits_tensor(layer.kvbits.wv_peak);
                log_kvbits_tensor(layer.kvbits.ck);
                log_kvbits_tensor(layer.kvbits.cv);
                log_kvbits_tensor(layer.kvbits.mu);
                log_kvbits_tensor(layer.kvbits.ef);
                log_kvbits_tensor(layer.kvbits.ef_peak);
                log_kvbits_tensor(layer.kvbits.enc_bias);
                log_kvbits_tensor(layer.kvbits.byte_idx);
                log_kvbits_tensor(layer.kvbits.var_idx);
                log_kvbits_tensor(layer.kvbits.s2);
                logged_kvbits_layer = true;
            }
        }
    }
}

llama_memory_i * llama_model_muse_glimmer::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && hparams.kvbits.n_codec > 0 && cparams.kvbits) {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

        LLAMA_LOG_INFO("%s: using kvbits KV cache memory\n", __func__);

        return new llama_kv_cache_kvbits(
                *this,
                params.no_alloc,
                params.type_k,
                params.type_v,
                !cparams.flash_attn,
                cparams.offload_kqv,
                params.swa_full,
                cparams.kv_unified,
                cparams.n_ctx_seq,
                cparams.n_seq_max,
                cparams.n_ubatch,
                nullptr,
                nullptr,
                nullptr,
                nullptr);
    }

    return llama_model_base::create_memory(params, cparams);
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    const bool use_kvbits = hparams.kvbits.n_codec > 0 && cparams.kvbits && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
    auto * inp_attn_iswa   = use_kvbits ? nullptr : build_attn_inp_kv_iswa();
    auto * inp_attn_kvbits = use_kvbits ? build_attn_inp_kv_kvbits() : nullptr;
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    if (use_kvbits) {
        // source rows can be evicted by this ubatch, so the encode must precede the cache writes below
        const auto & plan = inp_attn_kvbits->mctx->get_encode_plan();
        if (!plan.empty()) {
            const int64_t n_token = plan.size();
            const int64_t kv_dim  = 2*hparams.kvbits.h_kv*hparams.kvbits.d;

            auto * kv_exact   = inp_attn_kvbits->mctx->get_kv()->get_base();
            auto * code_state = inp_attn_kvbits->mctx->get_code_state();

            ggml_tensor * x = nullptr;

            for (uint32_t ic = 0; ic < hparams.kvbits.n_codec; ++ic) {
                const int32_t il = hparams.kvbits.codec_layers[ic];

                ggml_tensor * k_cache = kv_exact->get_k_storage(il);
                ggml_tensor * v_cache = kv_exact->get_v_storage(il);

                const int64_t n_embd_k = k_cache->ne[0];
                const int64_t n_embd_v = v_cache->ne[0];
                const int64_t n_rows   = k_cache->ne[1]*k_cache->ne[2];

                GGML_ASSERT(n_embd_k == (int64_t) hparams.kvbits.h_kv*hparams.kvbits.d);
                GGML_ASSERT(n_embd_v == (int64_t) hparams.kvbits.h_kv*hparams.kvbits.d);
                GGML_ASSERT(v_cache->ne[1]*v_cache->ne[2] == n_rows);

                ggml_tensor * k_flat = ggml_reshape_2d(ctx0, k_cache, n_embd_k, n_rows);
                ggml_tensor * k_rows = ggml_get_rows(ctx0, k_flat, inp_attn_kvbits->kvbits_k_src_idxs);
                // exact rows are stored divided by the cache scale and Hadamard-rotated for quantized types; the rotation is self-inverse
                if (ggml_tensor * scale = kv_exact->get_k_scale(il)) {
                    k_rows = ggml_mul(ctx0, k_rows, scale);
                }
                if (inp_attn_kvbits->self_k_rot[il]) {
                    k_rows = llama_mul_mat_hadamard(ctx0, k_rows, inp_attn_kvbits->self_k_rot[il]);
                }

                ggml_tensor * v_rows = nullptr;
                if (kv_exact->get_v_trans()) {
                    ggml_tensor * v_flat = ggml_reshape_2d(ctx0, v_cache, 1, ggml_nelements(v_cache));
                    ggml_tensor * v_elem = ggml_get_rows(ctx0, v_flat, inp_attn_kvbits->kvbits_v_src_idxs);
                    v_rows = ggml_reshape_2d(ctx0, v_elem, n_embd_v, n_token);
                } else {
                    ggml_tensor * v_flat = ggml_reshape_2d(ctx0, v_cache, n_embd_v, n_rows);
                    v_rows = ggml_get_rows(ctx0, v_flat, inp_attn_kvbits->kvbits_v_src_idxs);
                }
                if (ggml_tensor * scale = kv_exact->get_v_scale(il)) {
                    v_rows = ggml_mul(ctx0, v_rows, scale);
                }
                if (inp_attn_kvbits->self_v_rot[il]) {
                    v_rows = llama_mul_mat_hadamard(ctx0, v_rows, inp_attn_kvbits->self_v_rot[il]);
                }

                ggml_tensor * x_layer = ggml_concat(ctx0, k_rows, v_rows, 0);
                x_layer = ggml_reshape_3d(ctx0, x_layer, kv_dim, n_token, 1);

                x = x == nullptr ? x_layer : ggml_concat(ctx0, x, x_layer, 2);
            }

            ggml_tensor * encoded = ggml_kvbits_encode(ctx0, x,
                    code_state->get_ef(), code_state->get_ef_peak(), code_state->get_var_idx(), code_state->get_e_bias(),
                    inp_attn_kvbits->kvbits_dst_idxs, code_state->get_codes(),
                    hparams.kvbits.flush_block, hparams.kvbits.levels);

            ggml_set_name(encoded, "kvbits_encode");
            inp_attn_kvbits->kvbits_codes = encoded;
            ggml_build_forward_expand(gf, encoded);
        }
    }

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            if (use_kvbits) {
                cur = build_attn(inp_attn_kvbits,
                        NULL, NULL,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            } else {
                cur = build_attn(inp_attn_iswa,
                        NULL, NULL,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            }
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
            }

            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)
            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
            cb(gate, "attn_gate_proj", il);

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(model.layers[il].wo, cur);
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL,
                model.layers[il].ffn_gate, NULL,
                model.layers[il].ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    cur = build_lora_mm(model.output, cur);
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
