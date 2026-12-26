# KVBits decode math — implementation-neutral specification

Written from the paper + oracle behavior, in our own words, as the clean-room
contract for all kernel implementations (CPU reference, CUDA Pascal, HIP gfx906).
The oracle implementation is never copied; conformance is tested numerically
through the tensor-dump harness. Notation is ours.

## Storage model

Per token, ONE code vector z of r integers, each in the 16 odd levels
{-15,-13,...,+15}, stored packed two-per-byte (even-indexed variable in the low
nibble): r/2 bytes per token TOTAL — amortized across ALL layers. This is the
compression source: exact bf16 KV costs 2·H_kv·d·2·L bytes/token/layer-stack;
codes cost r/2 bytes once. For the reference codec (r=4096, 36 layers, H_kv=8,
d=128): 2048 B vs 147456 B → 72×.

The first `sinks` tokens (4) and the most recent `window` tokens (128) are
additionally kept as exact bf16 K/V — they never go through codes while in the
window. Codes are written in blocks of 16 tokens as they leave the window.

## Per-layer view of the shared code

Layer l does not own its codes. It reads a SLICE of the shared r-wide code
through per-layer folding matrices. The slice is `r_layer` wide, split:
- a global part: the first g2 even/odd variable pairs (same for every position)
- a band part: b2 = r_layer/2 - g2 bytes at cyclically-shifted offset s2(l, pos)
  (ring arithmetic mod the token's byte width — the band wraps)

Each layer's fold matrices are trained so that post-RoPE whitened keys/values
reconstruct through this shared representation. Whitening: keys are centered by
per-(layer,head) mean mu and scaled; the codec matrices absorb the whitening.

## Decode step — per layer, per query token, exact math

Inputs: q [H_q, d] post-RoPE query; packed codes Zp [n, stride] uint8 for the
coded region positions; exact kx/vx [n_e, H_kv, d] bf16 for sinks+window.
Constants: g = H_q/H_kv; scale2 = log2(e)/sqrt(d).

PASS 1 — scores in log2 units:
1. Fold query into code space:
   qh[h] = (q[h] * sK[kvh]) @ WK[kvh]        # [H_q, r_layer], kvh = h//g
   WK per-kv-head [d, r_layer]; sK per-kv-head scalar-scale vector.
2. Unpack codes of layer's slice in [all-evens | all-odds] order:
   evens = (byte & 15)*2 - 15; odds = (byte >> 4)*2 - 15; z_ord = [evens, odds]
   rows ordered [n, r_layer] — this ordering is part of the contract (the fold
   matrices are trained against it).
3. Coded scores:
   s_code[h, t] = qh[h] · z_ord[t]
                + sum_d(q[h,d] * cK_f[kvh, d])          # key-offset fold
                + scale2 * q[h] · R_pos(t) mu[kvh]      # RoPE-mean correction
   where R_pos(t) mu is the layer mean key re-rotated to position t (computed
   from theta/inv_freq exactly as the model's RoPE — position-indexed, so it
   can be precomputed or tabulated; position-dependent, NOT content-dependent).
4. Exact scores: s_ex[h, t] = scale2 * q[h] · kx[t, kvh]  (standard).
5. Single softmax over concat([s_code, s_ex]) — mathematically one softmax;
   implementations use flash-style online max/sum in exp2 space, merging the
   coded stream with the exact sink/window stream. exp2 because scores are
   already in log2 units.

PASS 2 — output:
6. u[h] = sum_t p_code[h,t] * z_ord[t]                # [H_q, r_layer]
7. oc[h] = (u[h] @ WV[kvh]) * sV[kvh] + (sum_t p_code[h,t]) * cV_f[kvh]
   WV per-kv-head [r_layer, d]; the second term is the value-offset fold
   weighted by total coded probability mass.
8. oe[h] = sum_t p_ex[h,t] * vx[t, kvh]               # standard exact part
9. out[h] = oc[h] + oe[h]                            # [H_q, d]

No key or value is ever materialized. Per-token memory traffic: r/2 bytes of
codes + the exact window, versus full KV in exact attention.

## Degenerate cases (contract edge semantics)

- n < 1 coded token: exact path only.
- Tokens inside window never read as codes even if already flushed (window
  membership dominates); the flush is one-way — codes are never deleted.
- Ring wraparound in the band part must be exact: positions whose band crosses
  the stride boundary read [s2:stride] then wrap to [g2 : g2+remainder].
- r_layer = 2*(g2+b2) always; the fold matrices bake any zero-padding.

## Numeric tolerance contract

fp32-accumulate reference implementation must match oracle CPU fp64-recast
within 1e-4 relative on logits for the same inputs; production kernels
(int8/DP4A paths) within 1e-2 with attention-output KL measured in the harness.
These numbers are initial gates, revisable ONCE with recorded evidence.
