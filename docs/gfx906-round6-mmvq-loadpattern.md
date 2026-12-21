# gfx906 round 6 - mmvq vec_dot load-pattern redesign (MoE decode)

Target: MoE expert matvecs on 35B-A3B decode (mul_mat_vec_q_moe_n1, ~43 us/layer,
~315 GB/s effective). Hypothesis after round-5 proved instruction-count cuts fail:
the bottleneck is the per-lane scattered-load pattern, not the math.

## Profile verdict (no PMC on gfx906, so empirical probes)

rocprofv3 exposed only KFD events, no SQ/TC counters (the PMC run hung and was
killed). A standalone HIP probe replicated the n1 kernel exactly:

- loads-only stub (same loads, no dp4a) == full kernel time -> CONFIRMED
  load-stream bound, math is free.
- Streamed 144MB cold (HBM regime, matches real decode): stock scattered
  (vdr=2, 2x u32 + 3x u16 + u32 dm + scattered q8) = 373-386 GB/s vs
  contiguous int4 (vdr=4, lane covers 32 contiguous elems) + ds.y min term =
  540-631 GB/s (+40-63%). int4 streaming roofline = 723 GB/s.
- Rejected: vdr=8/gl=4 (serial chain loses, 435), y-register-preload with
  rows_per_warp>rpw (grid collapse, 120-145 GB/s), LDS staging (same wavefront
  count, pointless).

## What was built then REVERTED

vecdotq.cuh: `VDR_Q4_K_Q8_1_MMVQ`/`VDR_Q5_K_Q8_1_MMVQ` 2->4 under `__gfx906__`,
new `vec_dot_q4_K_q8_1_gfx906`/`_q5_K_` impls: lane l covers qs bytes 16l..16l+15
(one aligned int4), owns 16 lo elems of sub-block 2*(l/2) + 16 hi elems of
sub-block 2*(l/2)+1; q8 side = 2 int4 + 2 ds (misaligned x4 on the 36B q8_1
blocks is legal on gfx906, hw splits); min term = 0.5*m*ds.y per sub-block
(ds.y = sum(x) is exact, drops the sum-dp4a chains). Q5_K adds a second int4
qh load + per-byte bit extract `(vq >> (2j+bit)) & 0x01010101) << 4`.
Correctness: probe bit-exact vs CPU ref; test-backend-ops
MUL_MAT_ID/MUL_MAT/MUL_MAT_VEC_FUSION 1369/1369 on ROCm2.

mmvq.cu: n1 heuristic for gl=8 needs lpr=16 (g_row=2 when bprx>=2).
GOTCHA: `__gfx906__` is a device-pass macro - on the HOST pass
get_vdr_mmvq returns the stock vdr, so the launcher computed gl=16 while the
kernel ran gl=8. Fix that was in place before revert: host-side
`vdr_dev = (Q4_K||Q5_K ? 4 : get_vdr_mmvq(type))` in the gfx906-only launch fn.
Any future arch-conditional vdr must mirror this on host.

## Results - whole-model FLAT, dead end

test-backend-ops perf (L2-resident loops, ROCm2, n_mats=160 n_used=8 n=1):

| shape | stock | int4 g_row=1 | int4 g_row=2 (best) |
|---|---|---|---|
| q4_K m=2048 k=512 (down-ish) | 17.44 us | 19.48 (-12%) | 15.53 (+12%) |
| q4_K m=512 k=2048 (gate/up)  | 16.11 us | 20.85 (-30%) | 16.41 (-2%) |

llama-bench 35B-A3B (-ngl 999 -fa on -ctk/ctv q8_0 -t8 -p512 -n64 -d8192 -r3,
LD_LIBRARY_PATH A/B): base 827.17/84.82 vs int4 826.83/84.75 = FLAT (-0.1%).

Reverted: whole-model flat (gate op-level flat, real down is Q5_K with no op
case measured, expected ~1% tg gain inside +/-3.3 noise). The isolated
streaming win does not translate: decode-layer expert reads are not pure-BW
bound in the real pipeline - the per-layer serialized latency chain is what
matters, not achievable HBM GB/s. Confirmed dead end: MoE matvec is not
beatable through load-pattern alone. Files reverted to HEAD.
