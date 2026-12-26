# KVBits codec training — implementation-neutral specification

Companion to DECODE-SPEC.md. Written from paper + oracle behavior in our own
words. The codec is trained ONCE per base model, offline, in PyTorch — llama.cpp
never trains, only consumes the artifact.

## What is trained — two matrices per layer, nothing else

- E_l: encoder [kv_dim, r_layer] — writes the code
- D_l: decoder [r_layer, kv_dim] — reads it back
- Initialized: D_l = frozen W columns of the layer's band; E_l = pseudo-inverse
- Everything else frozen: base model weights, whitening statistics, band layout

kv_dim = H_kv * d of the base model (per-head dims flattened per kv head pair:
keys and values share the code — the band layout interleaves them).

## The shared code is a LINEAR SUPERPOSITION across layers (critical)

The code vector z per token is r wide TOTAL. Each layer owns a band (global
part + cyclically-shifted local part, 64-aligned). Training encodes:
  h[t] = sum_l scatter((whitened_k_v_l[t]) @ E_l, band_l)
i.e. every layer's encoding is scattered into its band positions and SUMMED
into the single shared r-wide vector. The bands overlap partially — the
training learns E and D such that each layer can read its own signal back out
of the superposition. THIS is where the 72x comes from and why it generalizes
MLA cross-layer. Implementations must reproduce the exact band layout:
  band_slices(L, r, r_layer, g, cyclic): layer l reads global bytes [0, g)
  plus local [start_l, start_l + b) wrapping mod (r - g) if cyclic.
  Alignment: g and b multiples of 64 (32 packed bytes) for coalesced loads.

## Whitening (input preparation)

Keys are post-RoPE, whitened per (layer, kv-head) using frozen statistics
(mean mu, scales) captured from the base model over ordinary text BEFORE
training. Values likewise centered. The whitening statistics are part of the
frozen artifact — capture procedure: one exact-cache pass over calibration
text, collect per-head moments.

## Training step structure (per step, sequence of T=8192 tokens)

1. TEACHER pass (no grad): run model with exact cache; capture per-layer
   post-RoPE keys/values AND final hidden states ht.
2. ENCODE: whiten captured k/v, project through E_l, scatter-sum into shared
   h [T, r]; round to odd levels with STRAIGHT-THROUGH gradient
   (z = round(x) in forward, grad passes as identity); cast bf16.
3. STUDENT pass (grad enabled): run model again, but each layer READS
   codes decoded through D_l instead of true KV — except first SINKS=4 and
   last WINDOW=128 positions which read exact. Gradient checkpointing per
   layer (memory), the decode is differentiable (no rounding inside D-read).
4. LOSS: mean KL(teacher || student) over next-token distributions at
   positions past WINDOW. Computed chunked (512 rows) through lm_head —
   full vocab logits for all positions would be ~10GB.
5. Backward into E, D only. Adam variants per reference hyperparams.

## Position curriculum (important for long-context generalization)

Positions are randomized per step: tokens sit at positions offset randomly
within [0, 32768) — half the time contiguous, half with a gap jump — so the
codec learns position-correct behavior across full 32k range even though
sequences are only 8192 long. The rope-mean correction in DECODE-SPEC is
position-dependent, so this curriculum is what makes deep positions work.

## Data

Ordinary text: wikitext-train + python source files (2M tokens, deduped,
max 4096 tokens/file) + optionally model-self-generated samples. For fleet
coding-model codecs: python/code share should dominate — matches use.

## Health metrics + acceptance

- saturation: fraction of |z| at max level (15) — must stay low (~single-digit %)
- KL loss trajectory vs the frozen-W initialization baseline ("slip" eval)
- final gate: end-to-end retention evals (the published-codec equivalence
  test: our reimplementation reproducing their artifact's behavior on the
  harness captures is the phase-1a gate; muse codec retention is phase-1b)

## Memory/time scale (oracle reference, small models)

Qwen3-0.6B validates the pipeline fast (default oracle config). Qwen3-4B
codec artifact is 432MB because W is [r, total-kv-dim] — fleet models will
be multi-GB (GLM-5.3-class: plan artifact format accordingly). Training is
single-GPU hours-to-days at small scale; fleet scale TBD — measure on muse.
