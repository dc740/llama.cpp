# KVBits memory semantics — design contract for llama_kv_cache_kvbits

Derived from DECODE-SPEC.md. This is the state-machine contract the memory
class implements; implementation structure follows llama-kv-cache-dsv4.

## Stores

Per sequence, three logical stores:

1. `kv_swa` — the 39 sliding-window layers: standard llama_kv_cache with SWA
   eviction, completely unchanged semantics.
2. `kv_exact` — the 13 codec layers' exact rows. Holds ONLY:
   - sinks: positions 0..3, permanent (never evicted, never coded)
   - window: the most recent `window` positions (128)
   - flush slack: positions that left the window but are not yet encoded
     (bounded by flush_block + alignment slack, worst case 2*16 - 1 = 31)
   Capacity target per sequence: 4 + 128 + 32 = 164 rows (+ubatch slack).
   Compare: plain cache keeps n_ctx rows per layer — the memory win.
3. `codes` — the compressed store: [n_cells, stride=256] uint8 rows, one per
   encoded token, written once and never modified (flush is one-way).
   Content-derived only (codec layers are NoPE) — codes are invariant under
   position shift; only bookkeeping shifts.

## Token lifecycle (codec layers)

- A token's exact K/V rows live in `kv_exact` from write until BOTH:
  (a) the position has left the window (`pos < frontier - window`), AND
  (b) its block has been encoded. Eviction before both conditions is forbidden.
- Encoding groups positions in arrival order into blocks of 16 consecutive
  positions. Alignment is relative, NOT absolute-position-based: context shift
  renumbers positions, and any grouping is mathematically equivalent because
  each token's code compresses only its own K/V. When 16 consecutive
  out-of-window unencoded positions exist, the block encodes atomically:
  for each codec layer, read the 16 exact K/V rows, compute the folded encode
  (x @ E_f[l], scatter-add into h per var_idx, + e_bias, quantize odd levels,
  pack nibbles), write the 16 code rows. THEN the exact rows become evictable.
- Positions 0..3 (sinks) never encode. The first encode block starts at the
  first non-sink position; blocks cover only non-sink positions.

## Read semantics

- A query attends to: [sinks exact | coded region | window exact] as ONE
  softmax. Coded positions are always strictly behind the window boundary,
  hence behind every query position in the current and any future ubatch:
  the coded set needs NO per-query causal masking — all coded rows of the
  sequence are visible to all its queries. (Invariant proof: coding requires
  leaving the window; the window is behind the frontier; queries are at or
  ahead of the frontier-minus-window boundary.)
- Window membership dominates: a position inside the window reads as exact
  even if somehow already coded (defensive; should not occur).
- The exact sink/window rows are read from `kv_exact`; coded rows from `codes`.

## Sequence operations

- `seq_rm`: removing positions removes exact rows always; code rows only if
  the removed range includes coded positions (tail truncation after rollback
  never reaches coded rows because rejections/speculation only touch the
  window region — but implement general removal anyway).
- `seq_cp`: copy exact rows AND code rows (position-independent content).
- Context shift: exact rows shift/evict per existing mechanics; code rows
  shift their bookkeeping positions only — content unchanged. Encode-block
  grouping is order-based so shifting does not corrupt alignment.
- `state_write/read`: serialize code rows + exact rows + encode bookkeeping
  (next unencoded ordinal per sequence) — model on dsv4 comp_state I/O.

## Failure/edge contracts

- n_coded == 0: attention is exact-only (the common case for short contexts).
- Encode must never block decode: it is an in-graph op over 16-row blocks,
  cost is trivial per step (amortized 1/16 of a token per step).
- Memory sizing invariant: kv_exact rows per sequence never exceed
  sinks + window + 2*flush_block + ubatch slack; assert in debug builds.
