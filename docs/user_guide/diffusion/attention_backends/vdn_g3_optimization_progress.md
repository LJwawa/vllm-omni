# VDN G3 optimization progress

The MiniMax-H3 Ref2VA / Ascend work starts at the shared-page Eagle BSA
revision `9a7549506`. Each optimization is committed individually.
The [VDNH3 guide](vdnh3_attn.md#ascend-window-attention) describes the
underlying provider and its hardware requirements.

## BSA

| Item | Status | Feature switch and fallback |
| --- | --- | --- |
| B1. Four-stage preprocessing and pack fallback | Implemented. Both Eagle routes with a shared pack now default to PyTorch gather. | `vdn_npu_eagle_pack_backend: torch` (default), `triton` (previous kernel), or `torch_npsd` and `triton_page` (experimental). Unsupported packs use PyTorch. |
| B2. Shared KV and block table | Already implemented. Ordered 128-token pages are deduplicated within a layer. | `vdn_npu_eagle_paged: true` or `vdn_npu_eagle_fused_pool: true` on eligible inputs. The ordinary per-window provider is the fallback. |
| B3. Paged consumer | Implemented. Global query rows share the paged consumer and retain every valid key. Dense anchor frames use FlashAttention. | `vdn_npu_eagle_paged: true` (default `false`). Requires eager Ascend 910B4 and the matching MindIE-SD plugin and OPP from PR #930. |
| B4. Native RF pool, grouped score, and mask selection | Native kernels remain pending. Triton pools the rows. Grouped score can gather the pooled keys once for all jobs. | `vdn_npu_eagle_score_gather_once: true` (default `false`). |
| B5. Restore and gate | Each device task addresses one real head, removing the padded head lane for seven-head output. First use for each gate layout is checked against PyTorch. | `vdn_npu_eagle_fused_postprocess: true` (default `false`). |
| B6. Gate and communication padding | The existing restore kernel zeros sequence padding. A direct write into the reverse-Ulysses communication layout is pending C1. | The existing `vdn_npu_eagle_fused_postprocess` switch covers restore, gate and sequence padding. |
| B7. Joint attention and linear epilogue | Pending. The branches still restore and finish independently. | No joint switch. |
| B8. Mask statistics and engagement | Implemented. The default mask path skips the count reduction. Rank 0 can report calls for a full denoise pass. | `vdn_npu_eagle_mask_stats: true` enables mask diagnostics. `H3_OPT_ENGAGEMENT=1` enables host counts. Both are off by default. |

### B1. Pack backend selection

The supplied reproduction report records 100.6 ms/layer for the previous
Triton pack and 3.15 ms/layer for the PyTorch pack. These are reference
measurements. The report's four-stage PyTorch-pack baseline is 4.9 ms/layer.
The change selects the measured fallback by default and gives both the paged
and per-window shared-bank routes an explicit A/B control.

Set options under `per_role.minimax_h3.dit` in `--diffusion-attention-config`.
For example, this configuration selects the paged path and the PyTorch pack.
Use a positive sparsity to exercise all four preprocessing stages.

```yaml
per_role:
  minimax_h3.dit:
    backend: VDNH3_ATTN
    vdn_npu_provider: eagle_bsa
    vdn_npu_sparsity: 0.8
    vdn_npu_eagle_paged: true
    vdn_npu_eagle_require_paged: true
    vdn_npu_eagle_pack_backend: torch
```

CPU coverage checks provider configuration, grouped paging, tail zeroing
and the reference pack. An Ascend test compares both pack backends for exact
Q/K/V equality in both layouts. Ascend compile, device parity and warmed
768p profiling are pending. The working targets are pack below 2 ms/layer
and four-stage preprocessing around 3 ms/layer.

### B1. Query view

Set `vdn_npu_eagle_pack_q_view: true` with `torch`, `torch_npsd` or `triton_page` to reuse a
contiguous query span in grouped job order. Default is `false`. If grouping
reorders rows or the input is strided, pack gathers the original rows.
No changes to the KV layout, page table, masks or output order are needed.

Before adding global rows to the paged consumer, the reconstructed Ref2VA
window had one contiguous span of 35,280 query rows. The current paged
plan packs 80,731 rows from grouped ranges separated by anchor frames.
That case uses a gather. CPU tests verify shared storage for an eligible
span and exact output for strided or reordered layouts.

### B1. Paged KV pack

Set `vdn_npu_eagle_pack_backend: triton_page` with
`vdn_npu_eagle_paged: true` to test the page kernel. The CPU planner caches
up to two contiguous source runs per physical page. A device program
handles one page and one head, copying K and V directly to NPSD and zeroing
the unused page tail. Plans with a more fragmented page use the PyTorch
pack. The old row-index Triton implementation remains available as `triton`.

The reconstructed Ref2VA case has 1,111 one-run pages and 12 two-run pages.
CPU tests cover exact metadata, fallback output and custom-op shape
registration. The hardware test checks the page kernel bit for bit against
PyTorch for split pages, tail padding and strided input. Ascend compilation
and latency are pending.

### B1. Layout conversion before KV expansion

Set `vdn_npu_eagle_pack_backend: torch_npsd` with
`vdn_npu_eagle_paged: true` to convert source K/V to head-major storage
before gathering the physical pages. The regular PyTorch path converts
the expanded bank. In the reference layer the source has 52,282 rows and
the bank has 173,952 rows. The smaller transpose reduces the logical
transpose reads plus writes by about 872 MB per layer for seven BF16
heads of dimension 128. Device traffic and latency need NPU measurement.

For an output bank at most as large as the source, or for a TND consumer,
the backend uses the regular PyTorch gather. CPU tests check bitwise
parity, contiguous output, tail zeros and both fallback conditions.

### B4. Gather pooled keys once for grouped score

Set `vdn_npu_eagle_score_gather_once: true` to gather pooled keys for
all jobs with one index selection. The cached CPU plan stores the active
page IDs in grouped job order, including reuse, without the block table's
padding. Each score group views its own slice and uses the same matmul
and scaling as the baseline. The reconstructed 768p plan has five groups,
so this replaces five K-pool gather calls with one. It keeps all logical
K-pool rows live for the scoring stage. The default retains per-group
gathers to bound scratch memory.

CPU tests cover the packed page order, duplicates, padded columns, BF16
scores and end-to-end mask equality. The NPU A/B test measures this option
independently of pack. Reaching the reference's one-device-kernel score
stage still requires the native implementation.

### B4. Head-contiguous pooling

Set `H3_VDN_EAGLE_POOL_BACKEND=head` on the workers to try one full
128-by-128 FP32 reduction per page and head. NPSD keys are read in
contiguous head tiles. Partial Q and KV records divide by their actual
length. The default `legacy` stages eight rows at a time. A2 hardware
parity and latency for the new reduction are pending.

### B8. Optional mask statistics

The selector skips its final count reduction when Eagle needs only the
mask. Direct users of the custom op still get counts by default.
With `vdn_npu_eagle_mask_stats: true`, the sparse path computes and logs
the kept fraction over valid blocks. This synchronizes with the device.
Keep the default `false` for timing runs. CPU tests verify identical masks
and the presence or absence of counts. NPU timing is pending.

## F2. Paged consumer preflight

Set `vdn_npu_eagle_require_paged: true` together with
`vdn_npu_eagle_paged: true` for a run that must reach the paged consumer.
The first window dispatch checks the NPU dispatcher registration,
hardware, eager mode and page geometry before pack. A registered
`torch.ops.mindiesd.eagle_block_sparse_attention_paged` with a `PrivateUse1`
kernel is callable directly, including installations whose Python wheel
lacks the convenience wrapper. A schema or Fake/Meta registration alone
does not satisfy the check. Strict mode reports a
failed prerequisite as an error. The default `false` logs the reason and
uses the per-window path. CPU tests exercise both behaviors.

This covers the paged provider's dispatch checks. Service-wide startup
preflight for external payloads, memory and other G3 subsystems is pending.

## F3. Eagle engagement

Set `H3_OPT_ENGAGEMENT=1` in the worker environment. Rank 0 logs one JSON
summary at the end of each successful full MiniMax-H3 Ascend denoise pass.
The summary counts shared pack, pool, grouped score, select, paged and
per-window consumers, fused restore and paged fallback. These are host-side
dispatch counts. Device timings come from the profiler.

For a single 50-layer, eight-step pass with positive sparsity and strict
paging, the expected totals are 400 each for pack, pool, score, select
and paged BSA, with zero per-window consumer and paged fallback calls.
Set fused postprocessing to measure 400 fused restores as well.
`sparsity: 0.0` bypasses pool, score and select. CPU tests verify the
counters on exact and sparse routes. Step-mode batching and non-Eagle G3
operators do not have counters in this revision.

## F5. Single-layer profiling gate

### Reference layer from `eaglebsa`

The reference is the rank-0 device export `kernel_details.csv`, tasks
42849–42912. The companion `operator_details.csv` identifies the Python
entry as `mindiesd::eagle_block_sparse_attention_paged`.

| Stage | Reference task and dispatch |
| --- | --- |
| Dense windows | 42871 and 42874, one FlashAttention call per dense window |
| Pack | 42877, `_pack_allheads` |
| Pool | 42878, `H3RFPoolBlocks` |
| Grouped score | 42879, `H3RFGroupedScore` |
| Mask selection | 42880, `H3RFSelectMask` |
| Sparse attention | 42881, one paged Eagle call for 19 sparse jobs |

The selected layer has 52,282 source rows, 51,472 packed query rows, and
1,359 physical KV pages of 128 tokens. The mask is
`[19, 7, 134, 409]`. Use this geometry for like-for-like comparisons
when the original inputs are available. The separate 768p A/B check below
uses the same input across its own variants.

Run with `vdn_npu_eagle_require_paged: true` and
`H3_OPT_ENGAGEMENT=1` to verify the paged call first. A successful paged
pass has `paged_fallback=0` and `per_window_bsa=0`. Check for one paged
call and one invocation of each of the four stages per eligible layer
and step. The native score and select dispatches in the reference define
the outstanding device-kernel target. Compare masks before changing the
pack or grouped-score defaults.

### 768p Ref2VA A/B

The A2 test reconstructs the 768p Ref2VA window and uses the same seeded
BF16 Q/K/V, page table, and sparsity of 0.8 across the pack configurations.
It checks the packed tensor storage bits and the final mask before timing.
On the target Ascend worker, run the opt-in test from the repository root.

```bash
VLLM_TEST_VDN_G3_PROFILE=1 python -m pytest -s -q \
  tests/diffusion/attention/test_vdnh3_npu.py \
  -k profile_eagle_preprocessing_on_ref2va_geometry
```

The result reports warmed NPU event P50 and nearest-rank P95 for pack and
the complete four-stage window. For an end-to-end pass, record the rank 0
device trace with mask stats off and strict paging on. Match the paged
consumer count against the engagement log and use the device timeline to
attribute pool, score and select. The synthetic test excludes the consumer,
dense windows, output restoration and first-use planning or compilation.
Hardware results for the new pack are pending.

## Remaining migration

The following items track the reproduction report against this branch.
Existing switches in this section refer to verified repository settings.
Any new G3-specific switch belongs with its implementation.

### Linear branch

| Item | Current state and next dependency | Feature switch |
| --- | --- | --- |
| A1. Megakernel | The Ascend route calls the FLA frontend, which can select the fused pipeline. The reviewed payload requires 405 tokens per frame and 64–96 active frames. The current 768p case uses 1,008 tokens per frame and 35 active frames. | FLA dispatches by geometry and payload. |
| A2. Scan | FLA scan and scan segments appear in the existing VDN route. The stage-specific fusion and 768p comparison remain pending. | No separate G3 scan switch. |
| A3. Bridge | The existing recurrence produces the outside-window state. The G3 bridge contract and fusion remain pending. | No separate G3 bridge switch. |
| A4. Newton fusion | The report targets fewer standalone update and diagonal launches. The fused recurrence needs comparison with the existing FLA update. | No G3 Newton switch. |
| A5. Frame mean finish | The model computes frame means. A static frame map and fused finish need their own parity and device profile. | No G3 frame-mean switch. |
| A6. Q/K feature fusion | The linear branch builds its Q/K features in the frontend. A fused producer needs the same layout and precision. | No G3 Q/K feature switch. |
| A7. V consumer fusion | The frontend prepares values before passing them to the linear stage. A fused consumer remains pending. | No G3 V consumer switch. |
| A8. Readout, unpermute and gate | The model already computes readout normalization and gating. Fusion with restored row order remains pending. | No G3 readout switch. |
| A9. Spatial format and pack | A fused spatial transform for both Ref2VA grids remains pending. | No G3 spatial-pack switch. |

### Parallelism and fusions

| Item | Current state and next dependency | Feature switch |
| --- | --- | --- |
| C1. VDN Ulysses/Ring | The normal entry implements pure USP8, with packed QKV exchange, frame statistics, local-head Eagle, and reverse exchange for both branches. Gloo covers the layout. A2 HCCL and end-to-end media validation are pending. | `--usp 8 --ring 1 --tensor-parallel-size 1` with the Eagle A2 recipe. |
| C2. Reverse AICPU | The production VDN path needs the reverse exchange and its AICPU payload after C1. | No VDN switch. |
| C3. Gather bridge | The fused gather and linear bridge needs the VDN parallel row layout and state contract. | No VDN switch. |
| C4. All-to-all pack | The framework has a packed QKV exchange. VDN still needs C1 and its own gate/state packing. | `VLLM_OMNI_PACKED_QKV=1` for supported Ulysses paths. |
| C5. QKV auxiliary overlap | Pending a stream and lifetime contract for the VDN QKV exchange. | No VDN switch. |
| C6. Reverse overlap | Pending the reverse path and multi-rank timing. | No VDN switch. |
| D1. Quantized BMM and SwiGLU | Base H3 has an FC1/SwiGLU route. The VDN Ascend route needs a compatible quantized operator and checkpoint validation. | No VDN switch. |
| D2. Split norm, RoPE and concat | H3 already calls MindIE-SD split/norm/RoPE/concat on Ascend when available. The reference's QKV exchange layout remains part of C1/C4. | Selected by backend availability. |
| D3. Modulation | Indexed modulation is in the model. The G3 kernel and its VDN parity remain pending. | No G3-specific switch. |
| D4. Weight NZ | USP8 uses online W8A8. Widths above the QBMM limit are staged in bounded ND chunks. K5's host NZ prepacking and fixed slots remain separate. | `split_wide_npu: true` in the online INT8 config. |
| D5. Linear epilogue | The VDN-specific epilogue needs the intended linear output and communication layout. | No G3-specific switch. |

### Loading, media and follow-on experiments

| Item | Current state and next dependency | Feature switch |
| --- | --- | --- |
| E1. Resident and offloaded components | USP8 uses rank-local DiT layerwise offload after the loader fuses the adapter and quantizes weights. | `--diffusion-offload-config '{"mode":"layer","components":["dit"]}'`. |
| E2. AdaLN cache and warm steps | H3 has an AdaLN cache. G3 warm-step setup and timing for the Ref2VA workload remain pending. | `minimax_h3_ref_adaln_cache_path` in `--cache-config` for the Ref2VA cache. |
| E3. VAE encoder | H3 has a VAE encoder. The G3 encoder overlay and reference-media parity remain pending. | No G3-specific switch. |
| E4. VAE decoder | H3 has tiled and parallel decode settings. The G3 Ref2VA combination still needs device and media validation. | `--vae-patch-parallel-size`, `--vae-parallel-mode tile`. |
| E5. Qwen3-VL vision SP | The H3 text encoder path exists. A G3 vision SP overlay and uneven-input parity remain pending. | No G3 vision SP switch. |
| E6. Audio decode | The H3 pipeline decodes audio. G3 scheduling and A/V synchronization have yet to be measured for this route. | No G3-specific switch. |
| E7. Video decode | The H3 pipeline decodes video. G3 decode and streaming integration remain pending. | Existing VAE settings, as in E4. |
| E8. MP4 preencode | The H3 request path already exposes preencoding. The G3 codec and output timing still need a Ref2VA run. | Request extra `preencode_mp4`, with optional `preencode_batch_frames`. |
| G1. Reference KV isolation | Base H3 has isolation, but VDN currently rejects it because both branches need their reference rows. | Base H3 uses `--kv-isolate`. No VDN switch. |
| G2. DiTCache | Base H3 has CacheDiT integration. G3 step and quality validation for VDN remain pending. | No validated G3 VDN recipe. |
| G3. XAttention and AdaBSA v2 | Pending. The current sparse provider uses the Eagle block-score and mask contract. | No G3-specific switch. |

### Config and validation

| Item | Current state | Feature switch |
| --- | --- | --- |
| F1. Config recipe | The BSA recipe above uses the existing typed role config. A recipe spanning G3 linear, parallel, fusion and runtime settings still depends on those implementations. | `--diffusion-attention-config`. |
| F2. Preflight | Strict paging checks the first window. Service-wide startup and memory checks remain pending. | `vdn_npu_eagle_require_paged`. |
| F3. Engagement | Full denoise passes report Eagle counts. Step-mode and other G3 operations are pending. | `H3_OPT_ENGAGEMENT=1`. |
| F4. Precision | CPU parity and NPU tests cover the Eagle contracts. Long-geometry NPU, 50-layer and decoded-media checks remain pending. | Use `vdn_npu_sparsity: 0.0` for exact window attention and matching positive sparsity for BSA mask parity. |
| F5. Profiling | Opt-in single-layer A/B is ready to run. Layer-by-layer and end-to-end device evidence remain pending. | `VLLM_TEST_VDN_G3_PROFILE=1`. |
| F6. Fallback matrix | The Eagle options and their fallbacks are documented above. Extend the matrix when other G3 routes land. | Roll back each switch independently. |
| F7. Rollout | The BSA changes are staged behind separate options. The first gate is the 768p device run, followed by full denoise and media checks. | Start with the default PyTorch pack and enable experimental options one at a time. |
