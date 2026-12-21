# gfx906 round 6 - vec_dot load-pattern redesign (MoE matvec, decode)

Target: `mul_mat_vec_q_moe_n1` Q4_K on gfx906 (MI60), Qwen3.6-35B-A3B decode
expert matvecs (~4.7 MB streamed per launch, ~16-20 us, ~290-370 GB/s).
Follow-up to round 5: instruction-count reduction failed (-45% instr, -25% tg),
so this round tested whether the L1/LSU load *pattern* is the limiter.

## Method

No rocprof/omniperf on the host, so the profile is timing-based: a standalone
HIP microbenchmark reproducing the exact lane->data mapping of the packed
kernel (16 lanes per 144-byte Q4_K block, 2-4 row groups per wave64, runtime
upl loop) streaming a weight buffer with the same dp4a math. Variants at
2 MiB / 5 MiB (real working set) / 32-256 MiB / 1 GiB:

| variant | description |
|---|---|
| A | current pattern: 2x b32 strided qs + 3x u16 scales + b32 dm per lane |
| B | dense: 1x int2 at qs+8*lane + 1x uint4 broadcast header |
| C | pure uint4 stream + 1 dp4a (roofline) |
| D | vdr=4-style: gl=8 lanes/block, int2 loads, 8 rows/wave |
| E | LDS-staged: warp b128 -> LDS, ds_read vec_dot |
| F | prefetch all upl blocks to registers, then compute |
| G | A + ~22 pinned VGPRs (occupancy probe) |

## Results (MI60, GB/s of weight bytes)

| size | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| ~5 MiB (rpw=2-4) | 360-367 | 277-289 | 308-423 | 357-383 | 297-301 | 266-286 | 272-298 |
| ~1 GiB (rpw=2) | 642 | 483 | 710 | 641 | 474 | 453 | - |

Effective stream rate ramps smoothly with launch size (no L2 cliff):
~360 GB/s at 5 MB, ~540 at 32 MB, ~640-710 at 1 GB.

## Verdict: at launch-scale hardware ceiling - dead end

- At real working sets (~4.7 MB per expert matvec launch) EVERY variant is
  equal or worse than the current pattern; even a pure b128 stream (C) only
  reaches ~350-420 GB/s. The measured op-level rate (~290-370 GB/s for
  16-20 us launches) is already at the same-size ceiling.
- The limiter at this launch size is not the access pattern, not issue slots
  (round 5), not memory-level parallelism (F loses), and not wavefront count
  per byte (C has ~5x fewer wavefronts/byte and ties at 5 MiB). It is the
  short stream: per-launch ramp/drain plus limited outstanding-miss
  concurrency at ~2-4 occupancy waves.
- Occupancy is real but two-edged: pinning variant A to ~64 VGPR costs ~20%
  (366 -> 298 GB/s), yet capping `mul_mat_vec_q_moe_n1` registers via
  `__launch_bounds__(512,3)` (56 -> 39 VGPR, no spills) REGRESSED the op
  (16.2 -> 20.9 us) - the compiler spends those registers on load pipelining.
- g_row/rpw/nwarps env sweep on the real kernel: auto config already optimal;
  all forced configs equal or worse.
- Load-time weight repack cannot help: it can at most reach the pure-stream
  ceiling, which the current layout already matches.

Nothing landed. The remaining ~15% gap vs the microbench is the per-launch
quantize + dispatch overhead, not the matvec kernel.

## Follow-ups worth trying (not done)

- Merge/eliminate launches around the expert matvec (the q8_1 activation
  quantize kernel is ~10% of the 16 us op time) - scheduler-level, not kernel.
- If a future task wants the last few %: reduce per-launch fixed cost, not
  the load stream.

## Caveat - shared tree instability

Op-level numbers taken while another job was writing the same working tree
and a UI workload was starting up showed 15-30% run-to-run swings; only
A/B measurements within seconds of each other were trusted. Microbench
results (own binary, single .hip TU) are unaffected.

## Files

- Microbenchmark: standalone `vecstream.hip` (hipcc -O3
  --offload-arch=gfx906), not tracked in this repository.
- No source changes remain (probe edits reverted; tree matches dev-master).
