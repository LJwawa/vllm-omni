# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Window softmax of VDN-H3 (Video DeltaNet MiniMax-H3) hybrid attention.

A VDN checkpoint replaces each DiT block's dense self-attention with the sum of
two branches: an exact softmax over a chunk-aligned frame window, computed
here, and a linear-attention branch over everything outside that window, which
the model computes itself (``models/minimax_h3/vdnh3.py``).

The window in a packed ``[text | conditions | audio | video | pad]`` document:

* video frame ``t`` belongs to chunk ``t // chunk`` and sees whole chunks
  ``[c - radius, c + radius]`` (``chunk == 0``: frames ``t +- radius``);
* every non-video row is global: it sees, and is seen by, every row;
* ``anchor_frames`` makes the first and last frame dense as query rows
  (``rows``), as key columns (``columns``) or both;
* padding rows sit outside every window and come back as zeros.

The mask is executed as a union of dense attention calls, one per group of
query rows that share a key set, so each call is an ordinary FlashAttention
forward over gathered keys. Without window metadata (the token refiner, a dense
checkpoint) the backend is exactly ``FLASH_ATTN``.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
from vllm_omni.diffusion.attention.capabilities import ExecutionContext, ExecutionPathResult
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

VDN_ANCHOR_FRAME_MODES = ("none", "columns", "rows", "both")
VDN_SOFTMAX_GATE_KEY = "vdn_softmax_gate"
_PAGED_GLOBAL_QUERY_ROWS = 4096


@dataclass(frozen=True)
class VDNLayout:
    """One packed document's layout and the frame window over it.

    Both VDN branches read the same instance, so they split the keys exactly:
    the softmax branch covers the window, the linear branch everything outside
    it. Plain ints, so it hashes (the attention plan is cached on it) and never
    forces a device sync. Text rows are ``[0, text_len)``; the target video is
    ``num_frames`` t-major frames of ``frame_height x frame_width`` tokens
    starting at ``video_start``; rows at and past ``used`` are padding.
    ``chunk``, ``radius`` and ``anchor_frames`` define the window.
    """

    used: int
    text_len: int
    video_start: int
    num_frames: int
    frame_height: int
    frame_width: int
    chunk: int
    radius: int
    anchor_frames: str = "both"

    def __post_init__(self) -> None:
        if self.anchor_frames not in VDN_ANCHOR_FRAME_MODES:
            raise ValueError(f"anchor_frames must be one of {VDN_ANCHOR_FRAME_MODES}, got {self.anchor_frames!r}")
        if self.chunk < 0 or self.radius < 0:
            raise ValueError("VDN window chunk and radius must be >= 0")
        if not 0 <= self.text_len <= self.video_start <= self.video_end <= self.used:
            raise ValueError(f"invalid VDN layout: {self}")

    @property
    def tokens_per_frame(self) -> int:
        return self.frame_height * self.frame_width

    @property
    def video_end(self) -> int:
        return self.video_start + self.num_frames * self.tokens_per_frame

    def frame_rows(self, frame: int) -> tuple[int, int]:
        start = self.video_start + frame * self.tokens_per_frame
        return start, start + self.tokens_per_frame

    def window_bounds(self) -> list[tuple[int, int]]:
        """Inclusive, unclamped frame range ``[lo, hi]`` each video frame sees."""
        if self.chunk <= 0:
            return [(t - self.radius, t + self.radius) for t in range(self.num_frames)]
        return [
            ((t // self.chunk - self.radius) * self.chunk, (t // self.chunk + self.radius + 1) * self.chunk - 1)
            for t in range(self.num_frames)
        ]

    @property
    def dense_row_frames(self) -> tuple[int, ...]:
        if self.anchor_frames not in ("rows", "both"):
            return ()
        return tuple(sorted({0, self.num_frames - 1}))

    @property
    def dense_column_frames(self) -> tuple[int, ...]:
        if self.anchor_frames not in ("columns", "both"):
            return ()
        return tuple(sorted({0, self.num_frames - 1}))

    @property
    def full_cover(self) -> bool:
        """Every window spans the whole clip: the softmax branch is dense attention."""
        return all(lo <= 0 and hi >= self.num_frames - 1 for lo, hi in self.window_bounds())


def _merge(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, stop in sorted(r for r in ranges if r[0] < r[1]):
        if merged and merged[-1][1] >= start:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return merged


@functools.lru_cache(maxsize=16)
def window_plan(
    window: VDNLayout, device: torch.device, *, paged: bool = False
) -> tuple[tuple[int, int, torch.Tensor | None], ...]:
    """The window mask as ``(query_start, query_stop, key_rows)`` dense calls.

    ``key_rows`` indexes the valid prefix; ``None`` means every valid row. The
    query ranges partition ``[0, used)`` exactly.
    """
    full_cover = window.full_cover
    if not window.num_frames or (full_cover and not paged):
        return ((0, window.used, None),)
    globals_ = [(0, window.video_start), (window.video_end, window.used)]
    anchors = [window.frame_rows(f) for f in window.dense_row_frames]
    dense_rows = anchors if paged else _merge(globals_ + anchors)
    plan: list[tuple[int, int, torch.Tensor | None]] = [(start, stop, None) for start, stop in dense_rows]
    if paged:
        full_keys = torch.arange(window.used, dtype=torch.long, device=device)
        for start, stop in globals_:
            for origin in range(start, stop, _PAGED_GLOBAL_QUERY_ROWS):
                plan.append((origin, min(origin + _PAGED_GLOBAL_QUERY_ROWS, stop), full_keys))

    # Consecutive frames with the same window share one call (a whole chunk).
    bounds = window.window_bounds()
    groups: list[list[int]] = []
    for frame in range(window.num_frames):
        if frame in window.dense_row_frames:
            continue
        if groups and groups[-1][-1] == frame - 1 and bounds[groups[-1][-1]] == bounds[frame]:
            groups[-1].append(frame)
        else:
            groups.append([frame])
    for frames in groups:
        lo, hi = bounds[frames[0]]
        key_frames = set(range(max(lo, 0), min(hi, window.num_frames - 1) + 1))
        key_frames.update(window.dense_column_frames)
        key_ranges = _merge(globals_ + [window.frame_rows(f) for f in key_frames])
        start, stop = window.frame_rows(frames[0])[0], window.frame_rows(frames[-1])[1]
        if paged and key_ranges == [(0, window.used)]:
            tile_rows = _PAGED_GLOBAL_QUERY_ROWS if full_cover else stop - start
            for origin in range(start, stop, tile_rows):
                plan.append((origin, min(origin + tile_rows, stop), full_keys))
        else:
            key_rows = torch.cat([torch.arange(a, b, dtype=torch.long) for a, b in key_ranges]).to(device)
            plan.append((start, stop, key_rows))

    covered = sum(stop - start for start, stop, _ in plan)
    if covered != window.used:
        raise AssertionError(f"VDN window plan covers {covered} of {window.used} rows")
    return tuple(plan)


def windowed_attention(query, key, value, window: VDNLayout, attend) -> torch.Tensor:
    """Run ``window_plan`` with ``attend(q, k, v) -> out`` on [B, S, H, D] tensors."""
    out = torch.zeros_like(query)
    key, value = key[:, : window.used], value[:, : window.used]
    for start, stop, key_rows in window_plan(window, query.device):
        if key_rows is None:
            out[:, start:stop] = attend(query[:, start:stop], key, value)
        else:
            out[:, start:stop] = attend(
                query[:, start:stop], key.index_select(1, key_rows), value.index_select(1, key_rows)
            )
    return out


class VDNAttentionBackend(FlashAttentionBackend):
    """``FLASH_ATTN`` plus the VDN-H3 window for layers that publish one."""

    supports_paged_kv: bool = False
    supports_piecewise_spans: bool = False
    supported_platforms = ("cuda", "npu")

    @classmethod
    def supports_multi_doc_packed_varlen(cls, kv_cache_dtype: str | None = None) -> bool:
        # The window describes one document; co-batched requests run apart.
        return False

    @classmethod
    def validate_available(cls) -> None:
        if current_omni_platform.is_npu():
            # The concrete NPU provider is selected from the DiT AttentionSpec.
            return
        if not current_omni_platform.supports_diffusion_dense_flash_attention():
            raise ImportError(
                "VDNH3_ATTN runs its window as dense FlashAttention calls; FlashAttention is not available"
            )

    @staticmethod
    def get_name() -> str:
        return "VDNH3_ATTN"

    @staticmethod
    def get_impl_cls() -> type[VDNAttentionImpl]:
        return VDNAttentionImpl

    @classmethod
    def resolve_capabilities(cls, context: ExecutionContext) -> ExecutionPathResult:
        # FLASH_ATTN's verified paths do not describe the window.
        return ExecutionPathResult.unmigrated(cls.get_name(), context)


class VDNAttentionImpl(FlashAttentionImpl):
    _supported_kv_cache_dtypes = {"cuda": FlashAttentionImpl._supported_kv_cache_dtypes["cuda"]}

    def __init__(self, *args, backend_kwargs: dict | None = None, **kwargs) -> None:
        options = dict(backend_kwargs or {})
        provider = options.pop("vdn_npu_provider", None)
        sparsity = options.pop("vdn_npu_sparsity", None)
        eagle_fused_pool = options.pop("vdn_npu_eagle_fused_pool", False)
        eagle_fused_postprocess = options.pop("vdn_npu_eagle_fused_postprocess", False)
        eagle_paged = options.pop("vdn_npu_eagle_paged", False)
        eagle_pack_backend = options.pop("vdn_npu_eagle_pack_backend", None)
        eagle_pack_q_view = options.pop("vdn_npu_eagle_pack_q_view", False)
        eagle_mask_stats = options.pop("vdn_npu_eagle_mask_stats", False)
        eagle_require_paged = options.pop("vdn_npu_eagle_require_paged", False)
        eagle_score_gather_once = options.pop("vdn_npu_eagle_score_gather_once", False)
        if (
            provider is not None
            or sparsity is not None
            or eagle_fused_pool
            or eagle_fused_postprocess
            or eagle_paged
            or eagle_pack_backend is not None
            or eagle_pack_q_view
            or eagle_mask_stats
            or eagle_require_paged
            or eagle_score_gather_once
        ) and not current_omni_platform.is_npu():
            raise ValueError("VDN NPU provider options require an Ascend NPU")
        if not isinstance(eagle_fused_pool, bool) or (eagle_fused_pool and provider != "eagle_bsa"):
            raise ValueError("vdn_npu_eagle_fused_pool is a boolean option for the eagle_bsa provider")
        if not isinstance(eagle_fused_postprocess, bool) or (eagle_fused_postprocess and provider != "eagle_bsa"):
            raise ValueError("vdn_npu_eagle_fused_postprocess is a boolean option for the eagle_bsa provider")
        if not isinstance(eagle_paged, bool) or (eagle_paged and provider != "eagle_bsa"):
            raise ValueError("vdn_npu_eagle_paged is a boolean option for the eagle_bsa provider")
        if eagle_pack_backend is not None and (
            eagle_pack_backend not in ("torch", "torch_npsd", "triton", "triton_page") or provider != "eagle_bsa"
        ):
            raise ValueError(
                "vdn_npu_eagle_pack_backend must be torch, torch_npsd, triton or triton_page for eagle_bsa"
            )
        if not isinstance(eagle_pack_q_view, bool) or (eagle_pack_q_view and provider != "eagle_bsa"):
            raise ValueError("vdn_npu_eagle_pack_q_view is a boolean option for the eagle_bsa provider")
        if not isinstance(eagle_mask_stats, bool) or (eagle_mask_stats and provider != "eagle_bsa"):
            raise ValueError("vdn_npu_eagle_mask_stats is a boolean option for the eagle_bsa provider")
        if not isinstance(eagle_require_paged, bool) or (eagle_require_paged and not eagle_paged):
            raise ValueError("vdn_npu_eagle_require_paged is a boolean option that requires vdn_npu_eagle_paged=true")
        if not isinstance(eagle_score_gather_once, bool) or (eagle_score_gather_once and provider != "eagle_bsa"):
            raise ValueError("vdn_npu_eagle_score_gather_once is a boolean option for the eagle_bsa provider")
        super().__init__(*args, backend_kwargs=options or None, **kwargs)
        self._vdn_npu_provider = provider or "laser"
        self._vdn_npu_sparsity = float(sparsity or 0.0)
        self._vdn_npu_eagle_fused_pool = eagle_fused_pool
        self._vdn_npu_eagle_fused_postprocess = eagle_fused_postprocess
        self._vdn_npu_eagle_paged = eagle_paged
        self._vdn_npu_eagle_pack_backend = eagle_pack_backend or "torch"
        self._vdn_npu_eagle_pack_q_view = eagle_pack_q_view
        self._vdn_npu_eagle_mask_stats = eagle_mask_stats
        self._vdn_npu_eagle_require_paged = eagle_require_paged
        self._vdn_npu_eagle_score_gather_once = eagle_score_gather_once

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        extra = attn_metadata.extra if attn_metadata is not None else {}
        window = extra.get("vdn_window")
        if window is None:
            return super().forward_npu(query, key, value, attn_metadata)
        if (
            self.causal
            or attn_metadata.attn_mask is not None
            or attn_metadata.full_attn_spans is not None
            or extra.get("kv_cache_dtype") not in (None, "auto", "float")
            or extra.get("valid_kv_length", window.used) != window.used
        ):
            raise ValueError("VDNH3_ATTN on NPU requires the non-causal VDN window with unquantized packed Q/K/V")

        from vllm_omni.diffusion.attention.backends.vdnh3_npu import vdn_window_attention_npu

        logger.info_once(
            "VDNH3_ATTN NPU provider=%s sparsity=%g frames=%d tokens/frame=%d used=%d",
            self._vdn_npu_provider,
            self._vdn_npu_sparsity,
            window.num_frames,
            window.tokens_per_frame,
            window.used,
        )
        return vdn_window_attention_npu(
            query,
            key,
            value,
            window,
            provider=self._vdn_npu_provider,
            softmax_scale=self.softmax_scale,
            laser_input_scale=float(extra.get("laser_input_scale") or 1.0),
            sparsity=self._vdn_npu_sparsity,
            eagle_fused_pool=self._vdn_npu_eagle_fused_pool,
            eagle_fused_postprocess=self._vdn_npu_eagle_fused_postprocess,
            vdn_softmax_gate=extra.get(VDN_SOFTMAX_GATE_KEY),
            eagle_paged=self._vdn_npu_eagle_paged,
            eagle_pack_backend=self._vdn_npu_eagle_pack_backend,
            eagle_pack_q_view=self._vdn_npu_eagle_pack_q_view,
            eagle_mask_stats=self._vdn_npu_eagle_mask_stats,
            eagle_require_paged=self._vdn_npu_eagle_require_paged,
            eagle_score_gather_once=self._vdn_npu_eagle_score_gather_once,
        )

    def _dense(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        # With no metadata the parent runs one plain flash_attn_func call.
        return super().forward_cuda(query, key, value)

    def resolve_execution_path(
        self,
        context: ExecutionContext,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> ExecutionPathResult:
        if attn_metadata is None or attn_metadata.extra.get("vdn_window") is None:
            return super().resolve_execution_path(context, query, key, value, attn_metadata)
        return ExecutionPathResult.unmigrated("VDNH3_ATTN", context, path="window")

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        window = attn_metadata.extra.get("vdn_window") if attn_metadata is not None else None
        if window is None:
            return super().forward_cuda(query, key, value, attn_metadata)
        if query.shape[0] != 1 or query.shape[1] < window.used or key.shape[1] != query.shape[1]:
            raise ValueError(
                f"VDNH3_ATTN expects one packed document of >= {window.used} rows, got {tuple(query.shape)}"
            )
        logger.info_once(
            "VDNH3_ATTN window: frames=%d tokens/frame=%d video_start=%d used=%d chunk=%d radius=%d anchors=%s",
            window.num_frames,
            window.tokens_per_frame,
            window.video_start,
            window.used,
            window.chunk,
            window.radius,
            window.anchor_frames,
        )
        return windowed_attention(query, key, value, window, self._dense)
