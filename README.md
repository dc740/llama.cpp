# llama.cpp fork - dc740

Performance and correctness fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) for a specific serving regime: very large MoE models with routed experts resident in host memory, a multi-socket NUMA machine, and AMD gfx906 GPUs. It exists because that workload hits two problems stock llama.cpp does not solve well: CPU weight reads and expert uploads cross NUMA nodes, and gfx906 has no modern matrix instructions so the generic attention and decode paths leave performance on the table.

`dev-master` is the public integration branch and the branch to build. It is based on upstream master at `b11886` (`2280f0fd1`), not on current upstream master. `upstream-mirror-port` is the newer-upstream forward-port lane for the CPU-side work; it does not carry the gfx906 CUDA/HIP kernel line.

## branch map

Most topic branches are frozen development checkpoints. Their useful code is in `dev-master`; the branch tips are kept so the implementation and measurement history can be inspected. Several tips also carry a final `.gitignore` hygiene commit, so exact ancestry checks overstate the difference: the statuses below describe the substantive code.

| branch | status | purpose |
|---|---|---|
| `dev-master` | current integration branch | NUMA mirror, K3 IQ1 CPU kernels, gfx906 kernels/tuning, model compatibility fixes, and measured serving configuration |
| `upstream-mirror-port` | unmerged forward-port lane | clean 7-commit CPU-side port onto upstream `72a780e6a`: NUMA mirror, unsloth IQ1 types/x86/tiled kernels, `glm5next` alias, mirror fixes |
| `master` | stock baseline | upstream snapshot at `b11881` plus repository hygiene only; no fork optimizations |
| `dev-all` | abandoned/superseded | first integration attempt: original NUMA mirror plus the first uncorrected MLA attention patch; despite its old README text it does not contain the K3 or FA2 work |
| `numa-mirror` | merged, historical | original `--numa mirror` implementation on an old upstream base |
| `numa-mirror-v2` | merged in rebased form, historical | port of NUMA mirroring to the newer callback-copy scheduler architecture, plus the 1024-buffer mirror table |
| `fix-numa-mirror-tiled` | merged | routes tiled matmul weight reads through the mirror remapping instead of reading the primary pointer |
| `fix-mirror-bind` | merged, later refined | uses a bound anonymous home copy when primary page placement cannot be verified or controlled |
| `fix-mirror-bind-cap` | merged, later narrowed | caps unprobeable anonymous home copies at 40% of node free+reclaimable memory |
| `gfx906-mirror-replica-pin` | merged | page-locks mirror replicas through the GPU backend host-registration hook so expert uploads can use fast DMA |
| `k3-iq1-types` | superseded by the ported implementation | original scalar unsloth IQ1_XS/IQ1_XXS/IQ1_XXXS type support for Kimi-K3 UD quants |
| `k3-iq1-avx2` | superseded/extended | original AVX2/BMI2 vec_dot kernels for those IQ1 types |
| `k3-iqk-port` | merged | VNNI vec_dot plus tiled matmul for the three unsloth IQ1 types |
| `fa-mla-gfx906` | abandoned, unsafe first version | initial MLA 576/512 flash-attention dispatch patch; lacks the later gate fix and can select an unsupported tile kernel shape |
| `fa-mla-576` | merged in rebased form | corrected MLA 576/512 dispatch and fallback gate |
| `fa2-gfx906` | merged | FA2-style LDS-tiled flash attention for gfx906 head sizes 64/128/512 |
| `fa2-gfx906-d256` | merged, off by default | correct but slower experimental D256 attention variants and q8 tile loaders behind environment gates |
| `gfx906-vec-d256` | merged | shortens the stock vector-attention dp4a dependency chain for D256 on gfx906 |
| `gfx906-mmvq` | merged | gfx906 matvec and MoE launch tuning |
| `gfx906-opprof` | merged | environment-gated per-op GPU profiler used to guide the kernel work |
| `gfx906-gdn-state` | merged, later bug-fixed | folds the gated-delta-net recurrent state slot read into the GPU kernel |
| `gfx906-moe-n1` | merged | packed batch-1 MoE expert matvec for gfx906 decode |
| `gfx906-vecdot-attempt` | stale/empty public branch | current tip has no unique vec_dot experiment patch; the instruction-reduction attempt was measured negative and reverted |
| `fix-iq4nl-vdr` | merged | uses the IQ4_NL loop bound in `vec_dot_iq4_nl_q8_1` instead of borrowing the Q4_0 constant |
| `fix-mmq-tiling-revert` | merged | reverts upstream fused gate/up MMQ tiling that regressed gfx906 large-batch prompt processing |
| `fix-llama-bench-markers` | merged | removes a leftover merge-conflict marker from llama-bench usage output |

Important unbranched `dev-master` follow-ups include the file-backed mirror home-copy fix, the file-backed cap exemption, once-per-thread NUMA affinity, conv-state fusion, the GDN/KDA fused-state lifetime fix, CUDA profiling build fix, and the mirror memory-accounting/shared-anon fixes. They are part of `dev-master` even though no public topic branch carries their names.

## NUMA mirror architecture

`--numa mirror` is Linux-only and is designed for multi-socket hosts running large CPU-offloaded weights. It is not a small-model option: it trades a large amount of RAM for node-local bandwidth.

- Large host weight buffers (1 GiB and above by default) are replicated once per NUMA node. CPU matmul and MoE paths remap `src0` through the replica local to the thread's current node.
- The mirror picks a home node by majority vote over GPU PCIe NUMA locality. `GGML_NUMA_MIRROR_HOME=<node>` overrides that choice. The mirror sets a preferred home memory policy itself; external `numactl` or interleaving is not the intended configuration.
- Scheduler expert uploads do not use the calling thread's node. `ggml_sched_upload_src` remaps the upload source to the replica local to the destination GPU's NUMA node.
- Mirror registration is lazy during graph scan. Replicas are tied to the owning backend buffer lifetime, and the registry is serialized so buffer-address reuse does not leave stale replicas.
- File-backed primary mappings cannot be placed reliably with `mbind` or `move_pages`: sparse mappings probe as local before they are faulted, file-cache allocation follows the faulting thread, and cached file pages cannot be migrated. `dev-master` therefore builds a bound anonymous home replica for file-backed primaries.
- Anonymous primaries whose placement cannot be probed still use the 40% cumulative home-copy cap. File-backed primaries are exempt because the copy displaces their own reclaimable cache pages. Shared anonymous mappings reported as `/dev/zero (deleted)` are not misclassified as file-backed.
- Tiled CPU matmul, repacked matmul, and the expert-upload path all use the mirror remap. Replica pages can be registered with the GPU backend through the mirror pin hook, making the replica rather than only the primary eligible for pinned host DMA.
- `GGML_NUMA_MIRROR_MAX_BUFS` is 1024. The original 16-entry table was far too small for Kimi-K3's hundreds of expert-shard buffers.
- Memory accounting counts both active and inactive file pages as reclaimable and reports incomplete replication as degraded mode rather than silently falling back.

The memory cost is real: one extra full copy of every large CPU-resident weight buffer per extra NUMA node, plus a home anonymous copy in the cases described above. This fork assumes a host with enough RAM for that trade.

## CPU quantization and Kimi-K3 support

The fork carries the three unsloth IQ1 formats used by Kimi-K3 UD quants: `IQ1_XS`, `IQ1_XXS`, and `IQ1_XXXS` (type ids 64-66). The original branch added block layouts, grid tables, dequantization, traits, and scalar vec_dot. `dev-master` adds the x86 SIMD paths:

- AVX2/BMI2 index decode using `pdep`, grid lookup, and SIMD multiply/add, verified bit-exact against the scalar implementation in the original branch work.
- VNNI vec_dot kernels and tiled matmul integration in `k3-iqk-port`.
- Measured Kimi-K3 aggregate throughput improvement of 24-28% versus the pre-port build in the batched serving configuration below.

## gfx906 kernel work

gfx906 is a wave64 GCN/CDNA-class target without usable MFMA/WMMA matrix instructions for this path. The fork therefore uses VALU-packed arithmetic, LDS tiling, and launch-shape tuning instead of trying to reuse newer-GPU kernel assumptions.

- `fa2-gfx906` adds a custom flash-attention implementation: pair kernel for head dimensions 64/128, lane-per-key kernel for 512, LDS K/V tiles, online softmax, `v_dot2_f32_f16` for QK, packed fp16 FMA for PV, and no materialized SxS matrix. It integrates with the existing mask, sink, softcap, ALiBi, GQA packing, and parallel-block combine machinery.
- Native q8_0 K/V is supported for eligible head dimensions 64 and 128. `GGML_GFX906_NO_Q8` forces conversion back to fp16 for A/B testing.
- D256 custom attention exists but is experimental: correctness passes, measured model throughput regresses, and dispatch remains off unless `GGML_GFX906_D256` is set.
- The MLA 576/512 dispatch fix keeps absorbed-MLA shapes on GPU tile kernels when legal and falls back cleanly when the tile-kernel shape constraints are not met.
- `gfx906-vec-d256` widens the D256 vector-attention lane split from 4 to 8 on gfx906, shortening the serial dp4a chain.
- `gfx906-mmvq` tunes GCN matvec/MoE block and row launch parameters. The whole-model result was +3.7% decode throughput on Qwen27B; the generic GCN table change can also affect CDNA and is not verified there.
- `gfx906-moe-n1` adds a packed batch-1 MoE expert matvec. Op-level time dropped 30-42% on the target 35B expert shapes and whole-model decode improved by 14.5%.
- `gfx906-gdn-state` folds the recurrent-state slot read into the gated-delta-net kernel. The initial implementation was later fixed on `dev-master` so the gather ids stay alive until kernel execution and row indices are clamped.
- `dev-master` also fuses the single-sequence conv-state gather/concat/write-back pattern into `ssm_conv` when the exact shape and lifetime constraints match.
- The upstream fused gate/up MMQ tiling is reverted because it regressed gfx906 prompt processing by about 25-30% in GLM measurements.
- `GGML_GFX906_OP_PROF=1` enables a development profiler that times individual graph nodes with stream events and prints an aggregate table at exit. It is incompatible with CUDA-graph capture and is not a production feature.
- The separate vec_dot instruction-count experiment was a negative result: fewer issued instructions did not translate into throughput, whole-model decode regressed by 13-25%, and the patch was reverted.

## Model and speculative-decoding support

The upstream `b11886` base already contains the `qwen4exp` and `glm5-next` model implementations, NextN/MTP tensor plumbing, and the ngram speculative-decoding implementations. Those are inherited upstream features, not fork-authored additions.

The fork-specific model compatibility change is the `glm5next` alias: unsloth GLM-5.3-Flash GGUFs use `general.architecture=glm5next` and `glm5next.` metadata keys, while canonical llama.cpp spelling is `glm5-next`. `dev-master` maps the alias and preserves the file-declared key prefix so those files load.

Measured serving behavior, not a claim of universal quality or speed:

- GLM-5.3 draft-MTP with `--spec-type draft-mtp --spec-draft-n-max 3` improves single-stream decode to about 6.0 t/s with roughly 70% acceptance in the measured configuration.
- MTP plus parallel decode initially collapsed because upstream op offload steals batches of 32 or more onto the GPU and forces repeated expert uploads. `--no-op-offload` is required with the `-ot exps=CPU` serving recipe; with it, speculative and non-speculative parallel throughput are comparable.
- For Kimi-K3, the measured `--spec-type ngram-simple` configuration was net-negative on the real-chat workload (-9% decode throughput, about 4% acceptance), so it is not recommended here.
- Context length is limited by real memory, not RoPE extension. The maximums below are native-context serving measurements.

## measured (`dev-master`)

llama-batched-bench curve (`-t 32` GLM / `-t 30` K3, `--numa mirror`, experts on CPU, PP512 row, `-c 16384` GLM / `-c 8192` K3):

| model | config | single tg | agg tg @ streams | per-seq tg @ peak |
|---|---|---|---|---|
| GLM-5.3 UD-Q4_K_XL (744B, 435GiB) | `-ngl 99 -dev ROCm0 -ot exps=CPU` | 4.40 | **15.27** @24 | 0.64 |
| Kimi-K3 UD-TQ1_0 (2.8T, ~474GB) | `-ngl 99 -dev ROCm0,ROCm1,ROCm2 -ot exps=CPU` | 2.46 | **6.34** @24 | 0.26 |

K3 numbers include `k3-iqk-port` (VNNI vec_dot + tiled matmul for IQ1_XS/XXS/XXXS): +24-28% agg tg vs pre-port build. GLM peak is npl24; npl32 cliffs to ~2.5 (page thrash). Single = `-npl 1` decode.

Max serving ctx (llama-server, `--parallel 8`, prod flags, native max 1048576):

| model | max total ctx | per-slot | binding limit |
|---|---|---|---|
| GLM-5.3 | 147456 | 18432 | single 32GB VRAM: 19.1GB weights + ~44.5KiB/tok KV + ~3GB compute; 163840 loads but crashes on 8-way decode OOM |
| Kimi-K3 | 524288 | 65536 | ~6GB/GPU VRAM headroom after weight split; ~29KiB/tok KV |
| GLM-5.3-Flash Q8_0 | 786432 | 98304 | ~29GB VRAM (only ~7GB non-expert weights on GPU); 851968 would exceed the card |

Server-path notes: GLM `--spec-type draft-mtp --spec-draft-n-max 3` gives 6.0 t/s single-stream (~70% accept). The MTP+parallel collapse (~1.4 agg) was root-caused to upstream op_offload, not the gfx906 kernels: `GGML_OP_OFFLOAD_MIN_BATCH` defaults to 32, so any batch >=32 (spec verify at parallel-8 is 8x(1+3)=32 exactly; also prompt-mixed decode steps) steals MUL_MAT_ID onto the GPU and `sched_copy_experts` re-uploads all used experts H2D every pass (moe_cache_size=0). `--no-op-offload` restores it: spec+parallel 12.5 agg ~= nospec+parallel 12.3 (was 2.05 vs 11.27 with the flag on). Prod: add `--no-op-offload` to every `-ot exps=CPU` service. K3 server burst-8 (no spec) scales cleanly to ~5.4 agg at both 131072 and 524288 ctx. K3 `--spec-type ngram-simple` measured net-negative on real chat (-9% tg, ~4% accept) - removed from service recommendation.

GLM-5.3-Flash Q8_0 (~300B-class, 318GB, arch `glm5next`) runs the same mirror+exps=CPU recipe on dev-master: 9.6-9.8 t/s single-stream with `--spec-type draft-mtp --spec-draft-n-max 3` (~45-60% accept), 17.4 t/s aggregate at burst-8 with `--no-op-offload`, pp ~51 t/s (1389 tokens), vs 2.1 t/s for the old `-t 18` CPU-only unsloth-fork service and 6.54 t/s for GLM-5.3 prod. unsloth GGUFs declare `glm5next` (no dash) instead of canonical `glm5-next` - an alias plus file-declared KV-prefix spelling covers both. The gfx906 GPU gated_delta_net failure on prompt eval beyond ~415 tokens was fixed directly on `dev-master` in `57f72786a` (fused-state ids pinned via src[6], row clamps); `-ot ssm=CPU` is no longer required, and 10.04 t/s was verified. The MTP head is a full MoE layer, already covered by `-ot exps=CPU`.

`fix-mirror-cap` A/B (home-anon coverage ~46% -> ~100%, same run config): GLM pp512 13.47/10.17 (2 runs, noisy) tg512 9.92/6.87 vs 11.35/10.14 warm baseline - tg inside the historical 7.38-10.14 band; K3 5.49/4.18 vs 5.52/4.16; Qwen3.6-35B sanity 834/83 unchanged. Full coverage is not the tg bottleneck - residual remote-read cost is elsewhere (icache, barrier, KDA path).

Single-GPU `llama-bench` (-ngl 999 -fa on -ctk/-ctv q8_0 -t8 -p512 -n64 -d8192). Stock upstream on the same host/config: 27B 153/22, 35B-A3B 437/71:

| model | pp t/s | tg t/s |
|---|---|---|
| Qwen3.8-27B UD-Q6_K | 154.79 | 23.33 |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 831.27 | 84.7 |

Per-stream = agg/8: GLM ~1.4 t/s, K3 ~0.5 t/s per user. GLM scales further: npl16 agg 11.73, real chat API @16 streams 9.29 t/s. Do not run the batched -t28 mirror benches under `numactl --cpunodebind` - 28 threads oversubscribe one 18-core socket and tg drops ~30%.

## honest limitations

- `dev-master` is a performance fork on an upstream `b11886` base. It is not continuously rebased. Use `upstream-mirror-port` to inspect the CPU-side changes against newer upstream; that branch does not contain the gfx906 kernel stack.
- NUMA mirroring is Linux-only, memory-hungry, and useful only when the workload is large enough to benefit from node-local replicas. On a one-socket host it disables itself.
- Full mirror coverage did not raise measured decode throughput by itself. The remaining bottleneck is not explained by home-copy coverage alone.
- High parallelism can page-thrash: GLM aggregate throughput collapses at npl32 in the measured configuration even though npl24 peaks higher.
- The context table is a memory-fit result for one hardware configuration. It is not a promise that the same total context fits with different GPU counts, KV types, or batch shapes.
- Custom D256 flash attention is correct but slower than stock in the measured models and remains opt-in. The vec_dot instruction-count optimization was a negative result and is not present.
- Most gfx906 changes are architecture-specific. The MoE and matvec fast paths are not a general AMD GPU tuning claim; one GCN table change can affect other CDNA parts and is unverified there.
- MTP is model-dependent and parallel serving requires `--no-op-offload` in this CPU-expert recipe. Ngram speculation is not a free win; the measured K3 configuration was net-negative.
- The fork does not remove the host/device expert-copy cost. It makes the copies and CPU reads node-local; it does not make large CPU-offloaded models behave like fully GPU-resident models.

## build parameters (build-mirror, all measured numbers)

```
cmake -B build-mirror \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 \
  -DGGML_HIP_GRAPHS=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
  -DGGML_HIP_RCCL=OFF
```

Source-level knobs that matter (not env vars - compile-time `#define`):

- `GGML_NUMA_MIRROR_MAX_BUFS` = **1024** in `ggml/src/ggml-cpu/ggml-cpu.c` - original 16 silently overflowed on Kimi-K3's hundreds of ~1.5GB expert-shard buffers, falling back to unmirrored reads. Set at build time; no env override exists.
- `GGML_NUMA_MIRROR_HOME` env var exists for mirror home-node override. The normal mirror path picks the home node and memory policy itself.

## gfx906 attention controls

Flash attention must be enabled with `--flash-attn on`. Eligible gfx906 operations use the custom kernel automatically; unsupported shapes keep the stock path. Native q8_0 K/V is supported for head dimensions 64 and 128, plus experimental 256 when explicitly enabled. D512 still converts quantized KV to fp16. The fitting Qwen3.8-27B and Qwen3.6-35B-A3B GGUFs have head dimension 256 and keep stock attention by default.

| environment variable | purpose and behavior |
|---|---|
| `GGML_GFX906_NO_Q8` | A/B or troubleshooting switch: when set, disables native q8_0 K/V and restores conversion to fp16 before custom attention. Does not disable flash attention itself. Unset by default, allowing native q8_0 on eligible inputs. Conversion needs extra scratch memory and can be slower. |
| `GGML_GFX906_D256` | Experimental opt-in: set to `1` before startup to route eligible D256 attention through the custom kernel. Leave unset for stock dispatch. Correctness tests pass, but Qwen27B/35B benchmarks at 8K KV depth regress, so this is for development, not a recommended speed setting. |
| `GGML_GFX906_TILE_Q8` | Development switch for the D256 q8 tile-loader path. It dequantizes q8 rows during the global-to-LDS tile load, but the commit measurements are slower than the fp16 shadow path, so leave it unset for normal use. |
| `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` | GPU visibility filters that can change device numbering. With `CUDA_VISIBLE_DEVICES=1`, physical GPU1 appears as process-local `ROCm0`. Leave these unset when selecting physical GPU1 by its unremapped `ROCm1` name. |

`GGML_GFX906_NO_Q8` is read once per process. Any set value, including `0` or an empty string, disables native q8_0; use `unset GGML_GFX906_NO_Q8` to restore it and restart the process.

`GGML_GFX906_D256` also uses presence semantics and is cached per process; unset it and restart to restore stock D256 dispatch. To exercise D256 in the tests below, add `GGML_GFX906_D256=1` to each `env` command. These switches have no effect on other GPU architectures.

On the measurement host, physical GPU1 is on NUMA node 1; GPU0 is on node 0 and may be busy with other work. These correctness-test commands select only the ROCm backend on GPU1, not Vulkan, and bind CPU work and host allocations to node 1:

```bash
# Native q8_0 enabled where eligible:
env -u CUDA_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES \
    -u GGML_GFX906_NO_Q8 \
    numactl --cpunodebind=1 --membind=1 \
    ./build_devmaster/bin/test-backend-ops test -b ROCm1 -o FLASH_ATTN_EXT

# Same tests with q8_0 converted to fp16:
env -u CUDA_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES \
    GGML_GFX906_NO_Q8=1 \
    numactl --cpunodebind=1 --membind=1 \
    ./build_devmaster/bin/test-backend-ops test -b ROCm1 -o FLASH_ATTN_EXT
```

For `llama-cli` or `llama-bench`, use `--device ROCm1` with the same visibility settings and NUMA binding. Check `--list-devices` before running on a different host; device numbering and NUMA topology are host-specific.

## hardware (measurement host)

- Dell PowerEdge R740, 2x Intel Xeon Gold 6254 (Cascade Lake) @ 3.10GHz - 18 cores/socket, HT off, 36 cores total, 2 NUMA nodes
- ~1.5TB DDR4-2666 ECC across both sockets (dup channels, one set per node) - this is why mirroring weights per-node pays off: both sockets' memory bandwidth get used instead of crossing the UPI link
- 3x AMD Instinct MI50-class, gfx906:sramecc+xnack-, 32GB HBM2 each (~98GB total VRAM), ROCm; also exposed as RADV VEGA20 to Vulkan
- Model storage on NFS - 400+GB model loads take about 30 minutes; this is not part of steady-state serving cost
