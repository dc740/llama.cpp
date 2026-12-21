# gfx906 flash attention and decode-kernel notes

This document preserves the design constraints, measurements, and negative
results behind the gfx906 CUDA/HIP backend work. Unless explicitly marked as a
current rebase note, the runtime results are historical measurements from the
old development tree, not validation of the current branch.

## Hardware constraints

gfx906 (MI50/MI60) has no usable matrix instructions for this workload. MFMA
and XDLops are not available to the HIP compiler path, and rocWMMA/WMMA dispatch
excludes the architecture. Attention and quantized matvec kernels therefore have
to use VALU code.

Measured properties used by the design:

| resource | measurement | consequence |
| --- | --- | --- |
| `v_dot2_f32_f16` | about 5.8-5.9 TFLOPS | useful for fp16 QK dots, but quarter-rate |
| packed fp16 FMA | about 17 TFLOPS in rocBLAS-friendly shapes | prefer packed fp16 FMA where fp32 accumulation is not required |
| `v_dot4_i32_i8` | about 11 TIOPS | native q8_0 K/V attention and quantized matvec are viable |
| spread LDS uint4 reads | about 5.6 TB/s | wide LDS accesses are mandatory |
| padded multi-row LDS pattern | about 6.6 TB/s vs 1.65 TB/s unpadded | row padding is required for tiled attention |
| HBM2 stream | about 786-828 GB/s per card | decode kernels are often far below the nominal memory ceiling |

Other relevant facts:

- Wavefronts are 64 lanes.
- `__shfl_xor` lowers through an LDS-pipe exchange on this architecture. It is
  much slower than register-only DPP permutes and can become the bottleneck.
- `ds_read_b128` is the useful LDS staging width. Scalar 32-bit LDS reads waste
  the shared-memory pipe.
- Inline-asm dot2 sequences were slower and interfered with wide LDS reads;
  `__builtin_amdgcn_fdot2` scheduled correctly.
- Peer-to-peer device access was unavailable in the original three-card test
  system. Multi-GPU KV splitting was deferred.

## gfx906 flash-attention design

The pair kernel for head size 64 and 128 is the central design:

- Four lanes share one Q row. Each lane owns a slice of the head dimensions.
- K/V tiles are staged in LDS as padded half2 rows.
- QK uses `__builtin_amdgcn_fdot2` where available; partial dots are reduced
  across the four lanes.
- Probabilities are stored as fp16 and the PV accumulation uses packed fp16
  FMA folded into fp32 accumulators.
- Softmax is online and kept in fp32.
- `FATTN_GFX906_NBATCH_FA` is 64, corresponding to four 16-row K/V tiles.

A separate head-size-512 kernel uses a lane-per-key KQ phase, staged Q, and
aliased K/V tile storage. It exists mainly for completeness; it is restricted
by the generic dispatch requirements for large head sizes.

The implementation deliberately rides the common `launch_fattn` machinery
instead of duplicating it. That machinery supplies:

- optional conversion of K/V to fp16 scratch;
- mask scanning and `KV_max`;
- sinks, softcap, and ALiBi/max-bias arguments;
- GQA head packing through `ncols2`;
- parallel-block split-K and the usual online-softmax combine pass.

The kernel does not implement every feature of newer stock kernels. It must
not be selected for KV-row indirection/sparse attention, indexed bias, or
per-head masks. Unsupported cases must fall through to the stock vector, tile,
or MMA kernels.

## Native q8_0 K/V

The pair kernel can consume q8_0 K and V natively when the rows and strides
are suitably aligned:

- K tiles stage quantized bytes and per-block scales separately in LDS.
- The lane-local Q slice is quantized to int8. Because the slice lies inside
  one q8_0 block, one lane-local scale is exact.
- QK uses integer dot instructions and is rescaled to fp32 before softmax.
- V is dequantized during tile staging, so the PV phase remains the packed
  fp16 path.
- Odd or misaligned q8_0 rows fall back to the normal fp16 conversion path.

`GGML_GFX906_NO_Q8` forces the conversion path. The variable is checked once
per process; setting it to any value disables native q8_0 for the gfx906 pair
kernel. Scratch sizing and kernel selection use the same eligibility helper.

Historical op-level measurements at kv=7680, nh=8, gqa=8, with a mask:

| case | q8_0 converted to f16 | q8_0 native | f16 |
| --- | --- | --- | --- |
| D64, decode batch 1 | 185 GFLOPS | 595 GFLOPS | 523 GFLOPS |
| D64, batch 512 | 3.63 TFLOPS | 3.96 TFLOPS | not measured |
| D128, decode batch 1 | 320 GFLOPS | 584 GFLOPS | 720 GFLOPS |
| D128, batch 512 | 4.00 TFLOPS | 4.04 TFLOPS | 4.07 TFLOPS |

Historical correctness evidence on the old tree: 4048/4048 FLASH_ATTN_EXT
backend tests passed with native q8_0 enabled and again with conversion forced.
These results do not validate the current rebase.

## D256 experiments: retained but off by default

The fitting Qwen test models used head size 256, so several D256 variants were
built. They are development artifacts, not recommended production kernels.

### Pair-kernel extension

The pair kernel was extended to D256 with eight lanes per query row. It was
correct, but whole-model measurements were slower than stock dispatch:

| model | stock pp / tg (t/s) | custom D256 pp / tg (t/s) |
| --- | --- | --- |
| Qwen3.8-27B Q6_K | 153.35 / 22.03 | 137.03 / 19.52 |
| Qwen3.6-35B-A3B Q4_K_XL | 435.77 / 71.17 | 382.78 / 68.08 |

The first bank-conflict fix used an interleaved lane-to-dimension map and
improved the kernel substantially, but still lost to stock:

| case | old pair kernel | interleaved pair kernel | stock |
| --- | --- | --- | --- |
| decode batch 1, f16 | 535.8 us | 245.2 us | 112.0 us vector |
| decode batch 1, q8_0 | 641.2 us | 522.7 us | 197.8 us vector |
| batch 512, f16 | 41.4 ms | 35.0 ms | 12.2 ms tile |
| batch 512, q8_0 | 36.2 ms | 36.5 ms | 12.4 ms tile |

The remaining problem was structural: the lane-split dot requires cross-lane
reductions and LDS round trips, while the stock vector kernel keeps memory
parallelism high and the tile kernel uses register-blocked whole dots.

### Lane-per-key rewrite

A second D256 kernel copied the head-size-512 lane-per-key structure. It
removed the shuffle reduction but serialized a 512-byte key dot on one lane
and required a score-exchange round trip per tile. Best measurements were
still behind stock:

| variant | decode f16 | decode q8_0 | batch-512 f16 | batch-512 q8_0 |
| --- | --- | --- | --- | --- |
| interleaved pair kernel | 245.2 us | 522.7 us | 35.0 ms | 36.5 ms |
| lane-per-key TN=16 | 150.8 us | 257.4 us | 22.4 ms | 24.2 ms |
| best hybrid | 127.0 us | 222.5 us | 22.3 ms | 24.9 ms |
| stock reference | 112.0 us vector | about 176.6 us vector | 12.2 ms tile | 12.4 ms tile |

Conclusion: do not enable bespoke D256 kernels by default. They are retained
behind `GGML_GFX906_D256=1` only so a future profiling round can compare them
without resurrecting the code.

### Vector-kernel D256 tweak

One useful small change did survive: for D256 on gfx906, the stock vector
kernel uses 8 lanes per KQ dot instead of 4. This halves the serial dp4a chain.
Historical op timing improved q8_0 decode from 197.8 us to 176.6 us. Whole-model
generation changes were small but positive in the old tree (about +0.6% and
+1.5% on the two Qwen test models). Larger lane counts regressed.

### q8_0-native stock tile loaders

A third experiment dequantized q8_0 K/V inside the stock tile loader. It lost
about 13% to the existing one-shot conversion path and about 48% to native f16:

| case | decode | batch 512 |
| --- | --- | --- |
| q8_0 converted once to f16 | 178.6 us vector | 16.0 ms, 6.4 TFLOPS |
| q8_0-native tile loader | 177.9 us vector | 18.1 ms, 5.7 TFLOPS |
| f16 reference | 112.2 us | 12.2-12.3 ms, 8.4 TFLOPS |

The reason is amortization: the tile loader re-dequantizes the same KV once per
Q tile and parallel block, while the conversion path does it once. Byte savings
do not pay for repeated dequantization and scalar staging. Do not retry this
variant without a different tiling structure.

## Round 4 op profiler and non-attention decode profile

`GGML_GFX906_OP_PROF=1` enables a development-only per-node profiler in the
CUDA/HIP backend. It wraps each unfused graph-node dispatch in stream events
when CUDA graphs are inactive, aggregates elapsed GPU time by op, node name,
and output shape, and prints a sorted table at process exit. It is a no-op
when unset. Use `GGML_CUDA_DISABLE_GRAPHS=1` for meaningful per-node numbers;
event overhead can inflate small ops by roughly 10-25%.

Historical decode profile at depth 8192:

27B dense Q6_K, about 45 ms/token:

- MUL_MAT matvecs about 37 ms, 83% of token time.
- FLASH_ATTN_EXT about 3.3 ms.
- GATED_DELTA_NET about 1 ms.
- recurrent-state GET_ROWS about 1.9 ms.
- norms, unary ops, set-rows, copies, and other small ops about 5 ms.
- Prompt processing was much closer to the compute ceiling than decode.

35B-A3B MoE, about 14 ms/token:

- expert matvecs about 3.2 ms;
- the GDN chain about 4.8 ms;
- attention about 1.6 ms;
- router softmax/logits about 1.5 ms;
- small ops about 3 ms.

The key conclusion was that decode matvec was instruction/issue limited more
than bandwidth limited. At the same shape, f16 reached 674 GB/s while q8_0,
q4_0, and q6_K ran at lower or similar times despite very different byte
density. Configuration tuning had a modest ceiling; the follow-up instruction
reduction and load-pattern rewrites are documented as negative results in the
round-5 and round-6 files.

## MMVQ/MoE tuning that was retained

Historical retained configuration changes:

1. For non-fused single-column GCN matvec, Q6_K uses 4 warps instead of 2.
2. For non-fused single-column GCN matvec, Q4_K/Q5_K/Q6_K use 4 rows per block.
   The fused gate/up variant keeps the old layout because it regressed.
3. GCN MUL_MAT_ID maximum batch for Q4_K/Q5_K/Q6_K increased from 4 to 8.
4. The multi-token MoE kernel uses 4 rows per warp on VEGA20 instead of 2.
5. A packed single-token MoE kernel packs multiple rows per warp pass. Each
   power-of-two lane group covers consecutive quantized blocks of one row and
   uses a segmented shuffle reduction, avoiding shared memory.

Historical evidence in the old tree:

- Q6_K k=5120 single-column op timings improved by about 9% on large rows.
- Q4_K k=2048 improved by about 11% on large rows, with regressions accepted
  for very small grids.
- Qwen27B whole-model generation improved about 3.7%; Qwen35B-A3B was nearly
  flat from the tuning alone.
- The packed batch-1 MoE kernel reduced expert op time by about 30-42% and
  improved Qwen35B-A3B whole-model generation by about 14.5% in the old tree.
- Correctness then: 4989/4989 MUL_MAT, MUL_MAT_ID, and MUL_MAT_VEC_FUSION
  backend tests passed.

`GGML_GFX906_MOE_N1=0` disables the packed batch-1 MoE kernel. For tuning, a
value of `g_row,rows_per_warp,nwarps` forces its launch configuration. Unset,
`auto`, or `1` uses the heuristic.

## Current rebase notes

The current rebase is compile-validated only. The historical runtime evidence
above shows why the designs were worth preserving; it is not evidence that the
ported code is correct or fast on the current tree.

Important current interface constraints:

- The gfx906 attention kernels adapt to typed `launch_fattn` strides by
  launching K/V with `char` stride units and converting Q strides back to bytes.
- They are explicitly ineligible for KV-row indirection, indexed bias, and
  per-head masks.
- The current upstream tree already has tile-kernel support for MLA 576/512
  shapes and quantized K/V tile instances. The old MLA dispatch fix and the
  q8-native tile-loader experiment are therefore not needed.
- Current upstream fusion code already contains a more general convolution
  state fusion (ggml_cuda_try_fuse_ssm_conv_state / _hist). The old bespoke
  conv-state fusion is superseded.
- The old GDN fused state read is also superseded: the op now takes the state
  cache as a direct input and upstream already fuses the snapshot writeback
  (ggml_cuda_try_gdn_cache_fusion) plus replay and prologue inputs. The ids
  lifetime bug the old tree had to fix does not exist in this layout.
- A fully masked query row must produce zero, not NaN. The direct single-block
  store path of the ported kernels mirrors fattn_normalize for it; the split
  path gets the same handling from the shared combine kernel.
- Sparse mask compaction is an optimization the ported kernels do not use;
  they iterate the dense mask, which is correct but can be slower for
  n_kv_max-bounded attention shapes.
