# gfx906 round 5 - vec_dot inner loop optimization (task C)

Scope: `ggml/src/ggml-cuda/vecdotq.cuh` only (decode matvec `mul_mat_vec_q` inner loops).
Goal: cut instruction issue pressure on gfx906 for Q6_K (27B dense) and Q4_K/Q5_K (MoE experts).

## Result: NEGATIVE - reverted

A vdr 2 -> 4 rewrite (32 elements per `vec_dot` call, `__gfx906__`-gated) cut the
issued instruction count per element in the kbx loop substantially
(Q4_K -45%, Q5_K -45%, Q6_K -24%, Q8_0/Q4_0 ~-43%) but produced a large
whole-model regression on the target Q6_K model:

| build | pp512 t/s | tg64 t/s |
|-------|-----------|----------|
| baseline (same tree, stock vecdotq.cuh) | 153.68 | 21.77 |
| candidate v1 (vdr=4 rewrite)            | 148.64 | 18.79 |
| candidate v2 (+ split dp4a accumulators)| 150.86 | 16.42 |

Qwen3.8-27B-UD-Q6_K, llama-bench, -ngl 999 -fa 1 -t 8 -d 8192 -r 3, MI60 GPU2.
-13% to -25% tg. Splitting the two 8-deep dp4a accumulator chains into four
4-deep chains (v2) made it worse, so the cause is not simple dp4a dependency
serialization. Reverted `vecdotq.cuh` to HEAD; no functional changes remain.

## What was tried (all `#if defined(__gfx906__)`)

- `VDR_*_Q8_1_MMVQ` 2 -> 4 for Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K.
  Halves `vec_dot` calls per super-block and halves kbx loop iterations
  (`blocks_per_iter = vdr*warp_size/qi` doubles).
- Q4_K/Q5_K: 32 elems/call, `int2` x loads, 8 data dp4a, and the min term via
  `0.5 * m * ds.y` (two calls share each q8_1 block; `ds.y = d8*sum(q8)`).
- Q6_K: 32 elems/call covering two full 16-element sub-blocks
  (subA = low nibbles, subA+4 = high nibbles of the same 16 ql bytes),
  vh pre-shift `>> 2*side` so the high group needs no extra shift.
- Split accumulators (v2) to widen dp4a ILP - regressed further.

## Instruction counts (measured, `-S` compile of mmvq.cu, `mul_mat_vec_q<type,1,false,false,false>`)

| type | instr/iter old | instr/iter new | instr/elem old | instr/elem new | delta |
|------|----------------|----------------|----------------|----------------|-------|
| Q4_K | 266 | 290 | 4.16 | 2.27 | -45% |
| Q5_K | 334 | 370 | 5.22 | 2.89 | -45% |
| Q6_K | 195 | 295 | 3.05 | 2.30 | -24% |
| Q8_0 |  26 |  29 | 3.25 | 1.81 | -44% |
| Q4_0 |  35 |  41 | 2.19 | 1.28 | -42% |

num_vgpr: Q6_K kernel 64 -> 41, Q5_K 62 -> 41, Q4_K 53 -> 60.

## Why it lost anyway (hypotheses, unverified)

- The kernel may be limited by L1/LSU throughput rather than issue slots: with
  vdr=4 each thread issues 8 consecutive u16 ql/qh loads (Q6_K stays u16 because
  210-byte blocks are only 2-aligned for odd super-blocks), and the wave's
  per-instruction footprint gets sparser vs the vdr=2 interleave.
- Fewer threads per super-block (qi/vdr: 16 -> 8 for Q6_K) reduces the
  number of independent load streams in flight per warp.
- Doubling per-call work halves the iteration count, which may weaken the
  compiler's steady-state load pipelining across kbx iterations.

## Latent bug found (not merged, worth upstreaming separately)

`vec_dot_iq4_nl_q8_1` (vecdotq.cuh ~line 1609) borrows `VDR_Q4_0_Q8_1_MMVQ` as its
loop bound, so it silently changes coverage if the Q4_0 define is ever bumped.
Should use `VDR_IQ4_NL_Q8_1_MMVQ` instead (same value today).

A ds.y-based correction for Q2_K/Q3_K (drop the per-call `sum(q8)` dp4a) also
caused permuted-view MUL_MAT failures in the first iteration and was dropped
before root-causing; the failure mode is that permuted src0 MUL_MAT cases go
through a path where the fraction-of-block-per-call assumption breaks.

## Verification done

- `test-backend-ops -o MUL_MAT -o MUL_MAT_ID -o MUL_MAT_VEC_FUSION -b ROCm2`:
  1374/1374 passed with the candidate before revert.
- Whole-model A/B done with a same-tree baseline library after discovering
  that the pre-existing reference library predated other tree changes.

## Files

- `ggml/src/ggml-cuda/vecdotq.cuh`: reverted to HEAD (no changes).
- This file: documents the attempt for the next round.
