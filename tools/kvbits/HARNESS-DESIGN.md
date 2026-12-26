# Tensor-dump comparison harness — design (phase 0.5)

The test backbone for every kernel implementation. Principle: capture REAL
inputs/outputs from the oracle once, freeze them as binary artifacts, then
every reimplementation is tested offline against the frozen artifacts — no
PyTorch needed at test time, no oracle code in the test path, deterministic.

## Artifact format (frozen contract)

Directory per scenario: `captures/<model>-<scenario>/`
- `meta.json`: codec sha256, model, layer count, H_q/H_kv/d/r/r_layer/g2/b2,
  sinks, window, theta, seed, capture script hash
- `codec.bin`: the codec artifact as-consumed (or sha256 reference + path,
  since artifacts are large — decided: sha256 reference only, artifacts live
  in a known external location)
- per-layer capture files, raw little-endian fp32 with shape header json:
  - `q_in.{l}.bin` — real decode-step queries captured from a live oracle run
  - `zp.{l}.bin` — packed code bytes exactly as stored
  - `kx.{l}.bin`, `vx.{l}.bin` — exact sink/window tensors
  - `out_ref.{l}.bin` — oracle output for those exact inputs
  - `scores_ref.{l}.bin` — pre-softmax scores (catches errors earlier than
    the softmax output, which squashes magnitude information)

Why real captures, not synthetic: codec folding interacts with real weight
statistics; synthetic random inputs can pass while real inference fails.

## Capture procedure (run once per scenario, oracle side)

Script `tools/kvbits/capture.py` (PyTorch, external oracle checkout):
1. Load model+codec, run a fixed-seed prompt through kvbits attention
2. Hook the decode path at chosen layers: {0, mid, last} minimum — cheap and
   catches layer-indexing bugs (the cyclic band shifts per layer)
3. At chosen decode steps {first-coded-step, deep-step}: dump inputs+outputs
4. Scenarios: (a) boundary — first step with exactly 1 coded token;
   (b) typical — few hundred coded tokens; (c) band-wrap — positions where
   the cyclic band crosses the stride boundary; (d) long — 8k+ coded tokens
   for the numerics-under-accumulation test

## Test procedure (implementation side, zero torch)

`tools/kvbits/harness` (C++, links nothing but the kernel under test):
1. Load capture artifacts, run kernel, compare
2. Metrics per layer/step: max-abs-diff, max-rel-diff, KL of the implied
   attention distribution, output cosine similarity — ALL reported, gates
   per DECODE-SPEC tolerances
3. Byte-exact input loading: harness must reproduce z_ord unpacking from
   packed bytes — the unpacking is part of the contract being tested

## Ordering discipline

1. capture.py against oracle (validates capture correctness itself: reload
   artifacts, re-run oracle offline on them, must reproduce out_ref)
2. CPU reference kernel in plain C++ — becomes the executable spec
3. CUDA Pascal prototype validated against the same artifacts
4. llama.cpp integration: same harness invoked inside ctest against the
   ggml graph — integration bugs vs kernel bugs distinguishable because the
   kernel already passed standalone

## What this deliberately does NOT test

- End-to-end model quality (that's the phase-3/6 eval harness, separate)
- Encoding/flush path correctness — phase 1 concern, separate capture scenario
  added when the encoder is implemented (same harness shape, different hook)
- Performance — bench harness is separate; correctness harness runs tiny inputs
