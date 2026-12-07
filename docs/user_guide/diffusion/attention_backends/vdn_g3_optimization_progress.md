# VDN G3 optimization progress

The MiniMax-H3 Ref2VA / Ascend work starts at the shared-page Eagle BSA
revision `9a7549506`. Each optimization is committed individually.
The [VDNH3 guide](vdnh3_attn.md#ascend-window-attention) describes the
underlying provider and its hardware requirements.

## BSA

| Item | Status | Feature switch and fallback |
| --- | --- | --- |
| B1. Four-stage preprocessing and pack fallback | Implemented. Both Eagle routes with a shared pack now default to PyTorch gather. | `vdn_npu_eagle_pack_backend: torch` (default), `triton` (previous kernel), or `triton_page` (experimental). Unsupported packs use PyTorch. |
| B2. Shared KV and block table | Already implemented. Ordered 128-token pages are deduplicated within a layer. | `vdn_npu_eagle_paged: true` or `vdn_npu_eagle_fused_pool: true` on eligible inputs. The ordinary per-window provider is the fallback. |
| B3. Paged consumer | Already implemented. One call consumes sparse windows and the shared NPSD bank. | `vdn_npu_eagle_paged: true` (default `false`). Requires eager Ascend 910B4 and the matching MindIE-SD plugin and OPP from PR #930. |
| B4. Native RF pool, grouped score, and mask selection | Pending native kernels and NPU parity. The existing pool uses Triton Ascend. | No native switch in this revision. |
| B5. Restore and gate | Already implemented. The first eligible geometry is checked against the PyTorch implementation. | `vdn_npu_eagle_fused_postprocess: true` (default `false`). |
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
    vdn_npu_eagle_pack_backend: torch
```

CPU coverage checks provider configuration, grouped paging, tail zeroing
and the reference pack. An Ascend test compares both pack backends for exact
Q/K/V equality in both layouts. Ascend compile, device parity and warmed
768p profiling are pending. The working targets are pack below 2 ms/layer
and four-stage preprocessing around 3 ms/layer.

### B1. Query view

Set `vdn_npu_eagle_pack_q_view: true` with the `torch` or `triton_page` pack to reuse a
contiguous query span in grouped job order. Default is `false`. If grouping
reorders rows or the input is strided, pack gathers the original rows.
No changes to the KV layout, page table, masks or output order are needed.

The reconstructed Ref2VA window has one contiguous span of 35,280 query
rows. With a contiguous BF16 input this avoids approximately 126 MB of
logical reads and writes per layer. CPU tests verify shared storage on
the supported path, exact output and the strided/reordered fallbacks.
NPU view compatibility and timing are pending.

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
The first window dispatch checks the wrapper, operator registration,
hardware, eager mode and page geometry before pack. Strict mode reports a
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

The A2 test reconstructs the 768p Ref2VA window and uses the same seeded
BF16 Q/K/V, page table, and sparsity of 0.8 across five pack configurations.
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
