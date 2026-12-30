# KVBits serving integration - llama.cpp plan

Concrete integration plan for the coded KV cache (KVBits, arXiv 2612.40502v2)
into llama.cpp, for the muse codec exported by `export_muse.py`. All file
references are against the current llama.cpp tree; the numbers are for the
muse-glimmer artifact (52 layers, 13 NoPE full-attention codec layers, H_q=32,
H_kv=2, d=128, r=512, r_layer=384, g=64, levels=16, sinks=4, window=128,
flush block 16).

The consumed artifact is the output of `tools/kvbits/export_muse.py`
(`museg.export.pt`): per codec layer and kv head W_K [d, r_layer] and
W_V [r_layer, d] already in [even | odd] column/row order, folded key/value
biases cK_f/cV_f [d], whitening mean mu [d], whitening-folded encoder
E_f [2*H_kv*d, r_layer] with per-layer fp16 peak scales, encoder biases
enc_bias [r_layer] and e_bias [r], and the band layout table
(var_idx [r_layer], byte_idx [r_layer/2] per layer). Decode math contract:
`tools/kvbits/DECODE-SPEC.md`; executable fp32 reference:
`tools/kvbits/harness/kvbits_ref.cpp`.

## 1. The three runtime pieces

1. Code store + encoder (cache side): one code buffer per sequence, 256 bytes
   per token (r/2), plus the exact sink/window K/V rows for codec layers.
2. Fused attention op (graph side): for codec layers, replace the generic
   attention with a two-pass op over codes + exact sink/window rows.
3. CUDA kernel (backend side): the Pascal sm_61 implementation of that op and
   of the block-of-16 encoder.

## 2. Cache side: code store and the encode hook

Where K/V are written today:

- `src/llama-kv-cache.cpp:71` `llama_kv_cache::llama_kv_cache` allocates the
  per-layer `cache_%sk_l%d` / `cache_%sv_l%d` tensors (names at line 266).
- `src/llama-kv-cache.cpp:1632` `llama_kv_cache::cpy_k` and `:1667` `cpy_v`
  copy freshly computed post-RoPE K/V into the cache with `ggml_set_rows`
  during graph build; these rows carry the values the encoder needs.
- `src/llama-context.cpp:2530` `llama_context::decode` drives the ubatch loop;
  `process_ubatch` applies the memory context at line 2179
  (`mctx->apply()`). This is the place for a post-compute pass that finds
  tokens that just left the window and schedules their encode.

Encode hook: after `mctx->apply()`, for each sequence, count tokens whose
position dropped out of the window (pos <= n_kv - window). When a full block
of 16 (flush_block) has accumulated, run the encoder over those rows:

- For each codec layer l in `codec_layers`, read the 16 K/V rows from
  `cache_k_l%d` / `cache_v_l%d` (codec layers are NoPE, so the cached keys are
  the raw post-qk_norm keys the encoder needs), flatten head-major to
  x [16, 2*H_kv*d].
- h = sum_l scatter(x @ E_f[l], var_idx[l]) + e_bias, quantize to the 16 odd
  levels, pack two-per-byte (even variable in the low nibble), store into the
  code buffer row.
- The code buffer lives next to the cell data: a [n_cells, r/2] uint8 tensor
  in a new cache subclass (see below). Codes are written once and never
  deleted (DECODE-SPEC: the flush is one-way); window membership dominates at
  read time.

Cache sizing: the memory win comes from codec layers not keeping exact K/V
past the window. The current cache allocates one uniform kv_size per layer, so
do this as a new `llama_kv_cache_kvbits : public llama_memory_i` that composes
two stores, exactly the pattern of `llama_kv_cache_dsa`
(`src/llama-kv-cache-dsa.h`, two `llama_kv_cache` instances under one memory
interface): (a) an exact cache holding sliding layers plus only
sinks + window + flush-block slack rows for codec layers, (b) the code buffer
(r/2 bytes/token) plus the folded matrices (model aux data, loaded once).
Select it in `llama_model::create_memory_attn`
(`src/llama-model.cpp:3270`), the same factory that picks
`llama_kv_cache_iswa` for SWA models at line 3292. The sliding layers keep the
normal SWA path (muse sliding window is 2048).

Sink/window handling at read time: a query attends to
concat([sinks exact | coded region | window exact]) as one softmax. The
codec-layer attention must therefore always receive the exact sink+window
rows alongside the codes - mirroring how attention sinks are already carried
through llama.cpp (`ggml_soft_max_add_sinks` in `ggml/include/ggml.h:1683`,
`ggml_flash_attn_ext_set_sinks` at `:2339`).

## 3. Graph side: two-pass attention for codec layers

All model attention flows through `llm_graph_context::build_attn_mha`
(`src/llama-graph.cpp:3354`), called from the per-arch `build_attn` overloads
(e.g. lines 3672, 3809, 3905). For codec layers, add a sibling
`build_attn_kvbits` that emits one new op, modeled on the flash-attn branch
inside `build_attn_mha` (permuted q/k/v, `ggml_flash_attn_ext`, fused-node
registration at line 3419):

- inputs: q [H_q, d] (post-RoPE; codec layers are NoPE so q is unrotated),
  packed codes view Zp [n_coded, r/2], exact kx/vx views for the sink+window
  rows, W_K [H_kv, d, r_layer], W_V [H_kv, r_layer, d], cK_f/cV_f/mu
  [H_kv, d], and the per-layer band parameters (g2, s2, b2, stride from the
  artifact byte_idx table).
- pass 1 (scores in log2 units, per DECODE-SPEC steps 1-5): fold
  qh[h] = (q[h]*sK) @ W_K[h] once per query head (sK = 1 for this artifact,
  the scale2/whitening factors are already inside W_K); unpack the layer
  slice to [evens | odds]; s_code = qh . z_ord + q . cK_f + scale2 * q . mu
  (the RoPE-mean correction is a constant per head for NoPE layers);
  s_ex = scale2 * q . kx for the exact rows; single online softmax over
  concat([s_code, s_ex]) in exp2 space, merging the two streams with the
  running max/sum rescale - the paper's fused online softmax.
- pass 2 (steps 6-9): u = sum_t p_code(t) * z_ord(t); output =
  u @ W_V[h] * sV + (sum p_code) * cV_f[h] + sum_t p_ex(t) * vx(t).
- degenerate cases are contract (DECODE-SPEC): fewer than 1 coded token ->
  exact path only; ring wrap in the band slice must be exact.

Register the op as `GGML_OP_ATTN_KVBITS` next to `GGML_OP_FLASH_ATTN_EXT`
(`ggml/include/ggml.h:408`) with a CPU reference implementation first; the
`harness` validates the CUDA path against it (section 5).

## 4. sm_61 CUDA kernel requirements (paper section 2.3 kernel, Pascal port)

- Nibble unpack: the paper's branchless trick (OR nibble into the fp16 2^10
  exponent 0x6400, bitcast, subtract 1032.0f, then the odd-grid map
  2(v-8)+1 with the 2x folded into qh and the +1 into a scalar offset) needs
  fp16 ALUs. sm_61 has none, so unpack in fp32 instead: (b & 15) and (b >> 4)
  as integers, I2F, 2x - 15 - same value, and the 2x/+1 folding still applies
  to qh and the score offset. The 2x MUST fold into qh and the +1 into the
  per-tile scalar offset to match the fp32 reference exactly.
- Coded score products: codes are 4-bit signed-in-8-bit values; use DP4A
  (sm_61 has it) with qh quantized to int8 per tile and rescale, fp32
  accumulate. This is the DECODE-SPEC int8 path (1e-2 gate).
- Coalesced sector loads: tile loads (paper: B_T=64, B_K=128/256 byte tiles)
  with the col_raw / branchless ring-wrap formula from the paper; the wrap
  must reproduce `harness/kvbits_ref.cpp::layer_slice` byte-for-byte,
  including layers whose band crosses the stride boundary (muse layers 19+
  wrap; see the band table printed by export_muse.py).
- Bandwidth: the layer reads only r_layer/2 = 192 bytes/token (32 global +
  160 band bytes); the g=64/b=320 64-alignment already exists in the
  artifact for coalesced sector loads.
- Two-pass vs fused: the paper's dense-decode kernel is a single cooperative
  kernel (384 threads/block, 16 query heads over 32-token tiles, sector
  staged once in shared memory, partial sums merged with running rescale).
  Pascal has no cp.async (sm_80+), so stage via __ldg float4 loads into
  shared memory. Keep the two-pass kernel for prefill and as the validated
  fallback (it is what the paper retains for prefill/materialization), and
  start with the two-pass form for correctness.
- Encoder kernel: block-of-16 tokens, per token sum over 13 layers of
  x [512] @ E_f [512, 384] (or the fp16+peak form), scatter-add into h [512],
  add e_bias, round to odd levels with round-half-to-even (torch.round
  semantics, `train_codec.quantize_odd`), pack nibbles.

## 5. What already exists in tools/kvbits/harness/

- `kvbits_ref.h` / `kvbits_ref.cpp`: fp32 executable spec of the decode
  math - `layer_slice` (byte extraction with ring wrap), nibble unpack to
  [evens | odds], full two-pass decode with exp2 softmax. Every kernel is
  validated against this first, per DECODE-SPEC tolerances (fp32 ref 1e-4,
  int8/DP4A 1e-2).
- `harness.cpp`: frozen-artifact driver reading manifest.flat captures;
  reports max-abs, max-rel, cosine per capture. The artifact layout of
  `museg.export.pt` maps 1:1 onto its inputs (WK/WV in [even | odd] order,
  sK=sV=1, cK_f/cV_f, mu as the rope_m rows for NoPE layers, g2/s2 from
  byte_idx).
- `proto_cuda.cu`: sm_61 correctness prototype (naive fp32 decode step) -
  the kernel iteration starts from this file.
- `scaling_bench.cu`: speed-shape comparison, compressed decode vs exact
  attention, n = 1k..64k - use it to track the bandwidth goal (192 B/token/
  layer vs 512 B exact on muse).

Validation order: (1) export_muse.py --validate already gates the folded
artifact against the training path (see below); (2) frozen captures from the
torch reference into manifest.flat, C++ harness green on kvbits_ref; (3)
proto_cuda green on the same captures; (4) ggml op + CPU backend green; (5)
graph integration with llama.cpp end-to-end evals.

## 6. Integration order

1. Add muse model support (prerequisite; `src/models/` has no muse arch yet -
   sandwich norms, qk_norm + qk_scale_factor, gated attention output, softcap
   logits, hybrid sliding/full layers).
2. Artifact loading: load `museg.export.pt` as model aux data (same mechanism
   the DSA indexer tensors use), expose it through `llama_model`.
3. `llama_kv_cache_kvbits` memory (section 2) + encode hook in the decode
   loop + block-of-16 encoder kernel.
4. `GGML_OP_ATTN_KVBITS` with CPU reference, then the sm_61 CUDA kernel
   (section 4), gated by the harness.
5. Wire codec layers through `build_attn_kvbits` in the muse arch graph;
   sinks/window merge per section 3.
6. End-to-end: compare coded vs exact on the muse model, single-stream first,
   then batched serving; memory accounting for the freed codec-layer tails.

Export validation gate (already run, CPU-only, inside the training
container): folded encode vs direct training path max |h_f - h| = 3.6e-6
(rel 6.2e-7), quantized codes 100.0% identical, folded scores max rel err
8.3e-7, folded values 9.2e-7, fp16+peak packing rel err 2.4e-4. The exported
artifact is the source of truth for steps 2-5.