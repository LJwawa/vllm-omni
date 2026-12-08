# VDN-H3 Hybrid Attention

`VDNH3_ATTN` serves [VDN-H3](https://github.com/OpenVDN/vdn-minimax-h3), a
MiniMax-H3 checkpoint that replaces the self-attention of every DiT block with
a hybrid of two branches:

| Branch | Computed by | What it covers |
| --- | --- | --- |
| Window softmax | `VDNH3_ATTN` | Exact softmax between each video frame and the frames of its neighboring chunks |
| Video DeltaNet | The model | A linear-attention summary of the frames outside that window, seeded with the prompt |

The two branches are projected separately and summed. Text, condition, and
audio rows keep dense attention, so only video-to-video attention outside the
window is summarized rather than computed exactly.

## Supported models

| Model / checkpoint | Required adapter | Tasks | Steps | Parallelism |
| --- | --- | --- | --- | --- |
| `MiniMaxAI/MiniMax-H3` (FL2VA partition) | [`OpenVDN/vdn-minimax-h3`](https://huggingface.co/OpenVDN/vdn-minimax-h3) (`stage-dmd-step-250`) | T2VA, FL2VA | 8 | Tensor parallelism |

## Quick start

Serve the FL2VA partition with the OpenVDN release as the adapter:

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve MiniMaxAI/MiniMax-H3 --omni \
  --trust-remote-code \
  --task-type fl2va \
  --lora-path OpenVDN/vdn-minimax-h3 \
  --diffusion-attention-backend VDNH3_ATTN \
  --tensor-parallel-size 2 \
  --text-encoder-tp-size 2 \
  --vae-patch-parallel-size 2
```

Only the release's `stage-dmd-step-250/` directory (about 5 GB) is downloaded;
the base weights come from `MiniMaxAI/MiniMax-H3`. `--lora-path` also accepts a
local copy of the release or of that directory.

To run the DiT and text-encoder linears in FP8, add `--quantization fp8`; see
[FP8](#fp8) for what it changes.

Requests use the
[MiniMax-H3 HTTP API](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MiniMaxAI/MiniMax-H3.md#http-api-examples)
with 8 inference steps:

```bash
curl -sS -X POST "http://127.0.0.1:8000/v1/videos/sync" \
  -F 'prompt=A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes wide with interest.' \
  -F 'width=1344' \
  -F 'height=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=8' \
  -F 'seed=1000' \
  -F 'extra_params={"task":"t2va","duration":5}' \
  -o vdn_t2va.mp4
```

FL2VA requests with a first frame, a last frame, or both use the same
fields as for base H3; see the
[FL2VA examples](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MiniMaxAI/MiniMax-H3.md#2-fl2va-first-frame-to-video-and-audio).

The checkpoint is a DMD student distilled at 8 steps with H3's default video
and audio flow shifts of 12 and 3 and the Euler sampler. Requests with a
different step count, shift, or sampler are rejected.

## Ascend window attention

The [VDN G3 progress tracker](vdn_g3_optimization_progress.md) lists the
optimization switches and validation status.
The [A2 USP8 and Eagle reproduction](vdn_eagle_usp8_a2.md) covers Ref2VA
with W8A8, layerwise offload, RF 0.8 and rank-0 profiling.

The Ascend implementation uses BF16, one packed request per DiT forward,
tensor parallelism, and a resident DiT. Use an Ascend runtime with
`torch_npu` and the VDN frontend from [FLA-NPU PR #1394](https://github.com/flashserve/flash-linear-attention-npu/pull/1394)
with its matching 910B operator payload. Laser and Eagle also require
MindIE-SD with the corresponding custom operators.

Use the same command as above with `--enforce-eager`. Replace the backend
flag with this DiT-specific configuration for the Flash Attention baseline:

```bash
--diffusion-attention-config '{"per_role":{"minimax_h3.dit":{"backend":"VDNH3_ATTN","vdn_npu_provider":"flash_attn"}}}'
```

| Provider | Window calculation |
| --- | --- |
| `flash_attn` | `torch_npu.npu_fusion_attention` over all legal keys in each window |
| `laser` | MindIE-SD Laser over the same keys, with scoped KV reuse and bounded overflow recovery. This is the Ascend default |
| `eagle_bsa` | MindIE-SD Eagle over legal keys in TND layout. `vdn_npu_sparsity` defaults to 0. Set it to 0.8 in the DiT configuration to evaluate block selection |

Set `vdn_npu_eagle_fused_pool: true` in the DiT configuration to opt into four
preprocessing operators for sparse Eagle BF16 inputs with seven local heads
and head dimension 128. PyTorch NPU gathers Q/K/V by default. Set
`vdn_npu_eagle_pack_backend: triton` to compare the previous Triton pack
against `torch` on the same input. Triton Ascend pools the packed blocks,
dividing tails by their valid row counts. Grouped scoring and mask selection
use PyTorch NPU primitives. Identical legal K/V pages are packed and pooled once,
and each window reads its rows and mask for the TND Eagle consumer. Larger
plans and other head geometries use per-window preprocessing.

With the PyTorch, `torch_npsd` or `triton_page` pack, `vdn_npu_eagle_pack_q_view: true`
borrows a contiguous query span when the grouped order permits it.
The default is `false`.

Set `vdn_npu_eagle_paged: true` to pass all sparse windows in one call to
`eagle_block_sparse_attention_paged`. Each pack backend produces
head-contiguous NPSD storage. The paged kernel receives the INT32 page table
and true per-window lengths. Global query rows join the paged call with
all valid keys enabled. Dense anchor frames use FlashAttention.
`vdn_npu_sparsity: 0.0` keeps every legal block for numerical validation.
The experimental `vdn_npu_eagle_pack_backend: triton_page` uses a page
kernel for layouts with up to two contiguous source runs per KV page
and falls back to PyTorch for other layouts.
The experimental `vdn_npu_eagle_pack_backend: torch_npsd` transposes
the input K/V before gathering when the NPSD bank is larger than the
source.

`vdn_npu_eagle_mask_stats: true` logs the fraction of kept sparse blocks
and synchronizes with the device. The default `false` skips the reduction.
Set `vdn_npu_eagle_score_gather_once: true` to gather pooled keys once
for all score groups, retaining the gathered bank for the scoring stage.
The default gathers each group separately.

The paged route requires Ascend 910B4, Triton Ascend and the MindIE-SD
plugin plus matching Eagle OPP from
[MindIE-SD PR #930](https://gitcode.com/Ascend/MindIE-SD/pull/930).
The native entry validates the page table on the host, so this route
requires eager execution. An unavailable operator, unsupported device or
geometry, or graph capture selects the per-window route and logs the reason.
The provider calls the registered NPU operator directly, so a standalone
Python wrapper is optional.
For A/B tests that require paging, also set `vdn_npu_eagle_require_paged: true`
to report those prerequisites as an error before pack.

Example using the exact window mask and fused output restoration:

```bash
--diffusion-attention-config '{"per_role":{"minimax_h3.dit":{"backend":"VDNH3_ATTN","vdn_npu_provider":"eagle_bsa","vdn_npu_sparsity":0.0,"vdn_npu_eagle_paged":true,"vdn_npu_eagle_fused_postprocess":true}}}'
```

Set `vdn_npu_eagle_fused_postprocess: true` for deferred output restoration.
Eagle collects window outputs before restoring natural token order, applying
the BF16 softmax gate and zeroing padding. The Triton Ascend path fuses these
operations for one to eight local heads of dimension 128. The first eager
call for a new geometry checks the result bitwise against the Torch path.
Torch restoration handles other layouts and geometries that fail this check.

The explicit combination of `--task-type ref2va`, the official VDN adapter,
and `VDNH3_ATTN` loads the FL2VA-trained adapter into the native Ref2VA
transformer as an experimental transfer. Reference images, videos and audio
retain their native conditioning path. Only the target video is windowed.
CPU regression tests exercise the window and provider contracts. Ascend
generation quality and performance still require device validation.

## Window layout

The packed DiT sequence is `[text | conditions | audio | video | padding]`.
Within the video segment:

- frame `t` belongs to chunk `t // 5` and attends to every frame of chunks
  `c - 1` through `c + 1`;
- the first and last frames are anchors: they attend to, and are attended by,
  every row;
- text, condition, and audio rows attend to every row;
- padding rows receive zeros.

`VDNH3_ATTN` runs this layout as one FlashAttention call per group of frames that
share a key set, over gathered keys. Attention calls without window metadata,
such as H3's token refiner, run exactly as `FLASH_ATTN`.

The linear branch runs a bidirectional delta-rule recurrence over frames,
starting from a state written by the prompt. Each frame reads the recurrent
state accumulated before and after its window, so every frame still sees the
whole clip.

## Checkpoint loading

At startup the release's two LoRA adapters are fused into the H3 weights as
they stream in, and the linear-branch weights are attached to the DiT blocks.
The log reports the result:

```text
VDN-H3 stage-dmd-step-250: fused 259 LoRA targets, loaded 800 branch tensors
```

Because the adapters are fused into the weights, requests cannot attach
another LoRA. `VDNH3_ATTN` and the VDN checkpoint must be selected together:
another backend would run the hybrid weights as dense attention, so a mismatch
is rejected at startup.

## Performance

torch.compile is on by default. In addition to the DiT blocks, it fuses the
linear branch's per-token work: the short convolutions, activations, and the
readout norm and gate. `--enforce-eager` runs every piece eagerly.

The first request at each new resolution or duration also compiles, because
H3 skips the engine's startup warm-up. Send one request at the serving geometry
before measuring latency.

Set `--vae-patch-parallel-size` to the tensor-parallel size so that every rank
decodes video VAE tiles.

Reference latency on H200 for a 1344x768, 345-frame (about 104k-token) T2VA
request, after warm-up, with VAE patch parallelism:

| GPUs | Configuration | DiT time per step | Request time |
| --- | --- | --- | --- |
| 2 | VDN-H3, BF16 | 8.2 s | 75 s |
| 2 | VDN-H3, FP8 | 7.2 s | 68 s |
| 2 | Dense MiniMax-H3, BF16 | 15.4 s | 132 s |
| 8 | VDN-H3, BF16 | 2.9 s | 29 s |
| 8 | VDN-H3, FP8 | 2.8 s | 28 s |
| 8 | Dense MiniMax-H3, BF16 | 4.4 s | 41 s |

The dense rows run the same 8 steps with `FLASH_ATTN`. Request time covers
text encoding, the 8 denoising steps, VAE decoding, and returning the frames.

### FP8

`--quantization fp8` quantizes the same linears as base MiniMax-H3 (see
[Online FP8 quantization](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MiniMaxAI/MiniMax-H3.md#online-fp8-quantization)),
plus the linear branch's output projection. The branch's narrow gate and decay
projections stay in BF16. FP8 shifts outputs by about as much as it does for
base MiniMax-H3, so compare it against BF16 with the same seed before you
deploy it.

## Verify the window

The first DiT forward after startup logs the window geometry once:

```text
VDNH3_ATTN window: frames=102 tokens/frame=1008 video_start=1170 used=103986 chunk=5 radius=1 anchors=both
```

`frames` is the number of latent frames. `video_start` and `used` give the
video segment's first row and the number of valid rows in the packed sequence.
