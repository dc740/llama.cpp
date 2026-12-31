#pragma once

#include "llama-kv-cache.h"

#include <map>
#include <set>
#include <vector>

//
// llama_kvbits_code_state
//

// compressed-token rows and the encoder weights packed across the codec layers
class llama_kvbits_code_state {
public:
    llama_kvbits_code_state(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max);

    void clear(llama_seq_id seq_id, bool data);

    void copy_row(int64_t src, int64_t dst) const;

    uint32_t get_n_cells() const;
    uint32_t get_n_rows() const;
    uint32_t get_stride() const;

    int64_t row_index(llama_seq_id seq_id, uint32_t row) const;

    ggml_tensor * get_codes()   const;
    ggml_tensor * get_ef()      const;
    ggml_tensor * get_ef_peak() const;
    ggml_tensor * get_var_idx() const;
    ggml_tensor * get_e_bias()  const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    const uint32_t n_cells = 0;
    const uint32_t n_rows  = 0;
    const uint32_t stride  = 0;

    llama_memory_bufs ctxs_bufs;

    ggml_tensor * codes   = nullptr;
    ggml_tensor * ef      = nullptr;
    ggml_tensor * ef_peak = nullptr;
    ggml_tensor * var_idx = nullptr;
    ggml_tensor * e_bias  = nullptr;
};

struct llama_kvbits_encode_plan {
    std::vector<llama_seq_id> seqs;
    std::vector<llama_pos>    positions;
    std::vector<int32_t>      src_rows;
    std::vector<uint32_t>     code_rows;
    std::vector<int64_t>      dst_rows;

    size_t size() const {
        return positions.size();
    }

    bool empty() const {
        return positions.empty();
    }
};

//
// llama_kv_cache_kvbits
//

// utilizes two instances of llama_kv_cache:
//   the first instance is the small exact sink/window/flush store of the codec layers
//   the second instance is for the SWA layers and is unchanged from the iswa memory

class llama_kv_cache_kvbits : public llama_memory_i {
public:
    llama_kv_cache_kvbits(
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
        const  layer_share_cb & share);

    llama_kv_cache_kvbits(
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
        const  layer_share_cb & share);

    ~llama_kv_cache_kvbits() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache_kvbits specific API
    //

    llama_kv_cache * get_base() const;
    llama_kv_cache * get_swa () const;

    llama_kvbits_code_state * get_code_state() const;

    uint32_t get_n_ubatch() const;
    uint32_t get_n_seq_max() const;
    uint32_t get_flush_block() const;

    // per-sequence coded-row capacity and rows ordered by position, as global rows in the code tensor
    uint32_t get_n_code_rows_per_seq() const;
    uint32_t get_n_coded(llama_seq_id seq_id) const;
    bool is_coded(llama_seq_id seq_id, llama_pos pos) const;
    void get_coded_rows(llama_seq_id seq_id, int32_t * dst) const;

    // codec constants rotated into the exact-cache basis, or nullptr when that cache side is not rotated
    ggml_tensor * get_wk_rot(int32_t il) const;
    ggml_tensor * get_wv_rot(int32_t il) const;
    ggml_tensor * get_ck_rot(int32_t il) const;
    ggml_tensor * get_cv_rot(int32_t il) const;
    ggml_tensor * get_mu_rot(int32_t il) const;

private:
    friend class llama_kv_cache_kvbits_context;

    struct codec_rot {
        ggml_tensor * wk = nullptr;
        ggml_tensor * wv = nullptr;
        ggml_tensor * ck = nullptr;
        ggml_tensor * cv = nullptr;
        ggml_tensor * mu = nullptr;
    };

    struct seq_state {
        std::set<llama_pos> sinks;

        // position -> per-sequence code row
        std::map<llama_pos, uint32_t> coded;

        std::set<uint32_t> free_rows;
        uint32_t next_row = 0;

        void clear();
    };

    const bool unified;

    const uint32_t n_seq_max = 1;
    const uint32_t n_ubatch  = 1;
    const uint32_t n_ctx     = 0;

    const uint32_t sinks       = 0;
    const uint32_t window      = 0;
    const uint32_t flush_block = 0;

    std::unique_ptr<llama_kv_cache> kv_base;
    std::unique_ptr<llama_kv_cache> kv_swa;

    std::unique_ptr<llama_kvbits_code_state> code_state;

    llama_memory_bufs codec_rot_bufs;
    std::map<int32_t, codec_rot> codec_rots;

    std::vector<seq_state> seqs;

    // scratch state used only while kv_base->prepare() simulates a batch
    std::vector<seq_state> prepare_seqs;
    std::vector<llama_kvbits_encode_plan> prepare_plans;
    uint32_t prepare_applied = 0;
    bool prepare_active = false;

    llama_memory_context_ptr prepare_batch(std::vector<llama_ubatch> && ubatches);

    std::vector<seq_state> & active_seqs();
    const std::vector<seq_state> & active_seqs() const;

    bool can_evict_exact(const llama_kv_cells & cells, uint32_t idx) const;

    void init_codec_rotation(const llama_model & model, const llama_hparams & hparams);

    void record_arrivals(std::vector<seq_state> & states, const llama_ubatch & ubatch) const;
    void plan_encode(std::vector<seq_state> & states, llama_kvbits_encode_plan & plan, llama_seq_id seq_id, uint32_t n_plan_max) const;
    void prepare_hook(const std::vector<llama_ubatch> & ubatches, uint32_t i, const llama_ubatch & ubatch);

    bool commit_encode_plan(const llama_kvbits_encode_plan & plan);

    uint32_t alloc_code_row(seq_state & state) const;

    void seq_state_clear(llama_seq_id seq_id);
    void seq_state_rm(seq_state & state, llama_pos p0, llama_pos p1) const;
    void seq_state_add(seq_state & state, llama_pos p0, llama_pos p1, llama_pos shift) const;
    void seq_state_div(seq_state & state, llama_pos p0, llama_pos p1, int d) const;

    void state_write_codes(llama_io_write_i & io, llama_seq_id seq_id) const;
    void state_read_codes (llama_io_read_i  & io, llama_seq_id seq_id);
};

class llama_kv_cache_kvbits_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    llama_kv_cache_kvbits_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_kvbits_context(
            llama_kv_cache_kvbits * kv);

    // used to create an update context
    llama_kv_cache_kvbits_context(
            llama_kv_cache_kvbits * kv,
            llama_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    llama_kv_cache_kvbits_context(
            llama_kv_cache_kvbits * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_swa,
            std::vector<llama_ubatch> ubatches,
            std::vector<llama_kvbits_encode_plan> plans);

    virtual ~llama_kv_cache_kvbits_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_kvbits_context specific API
    //

    const llama_kv_cache_context * get_base() const;
    const llama_kv_cache_context * get_swa()  const;

    const llama_kvbits_encode_plan & get_encode_plan() const;

    llama_kvbits_code_state * get_code_state() const;
    llama_kv_cache_kvbits   * get_kv() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;
    std::vector<llama_kvbits_encode_plan> plans;

    llama_kvbits_encode_plan reserve_plan;

    const llama_memory_context_ptr ctx_base;
    const llama_memory_context_ptr ctx_swa;

    const llama_memory_status status;

    llama_kv_cache_kvbits * kv = nullptr;
};
