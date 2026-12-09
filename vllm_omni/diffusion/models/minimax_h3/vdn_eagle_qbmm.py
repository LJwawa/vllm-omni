# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MindIE-SD Eagle QBMM and SwiGLU for standard VDN W8A8 FC1."""

from functools import lru_cache

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.vdnh3_npu import _record_eagle_engagement

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def eagle_swiglu():
    try:
        from mindiesd.layers._custom_ops import eagle_quant_batch_matmul_swiglu
    except ImportError as exc:
        raise RuntimeError("Eagle QBMM SwiGLU requires the matching MindIE-SD plugin and OPP") from exc

    packet = getattr(torch.ops.mindiesd, "eagle_quant_batch_matmul_swiglu", None)
    op = getattr(packet, "default", None)
    if op is None or not torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), "PrivateUse1"):
        raise RuntimeError("MindIE-SD has not registered the NPU Eagle QBMM SwiGLU kernel")
    return eagle_quant_batch_matmul_swiglu


def run_eagle_qbmm_swiglu(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    import torch_npu

    rows = x.reshape(-1, x.shape[-1]).contiguous()
    quantized, scales = torch_npu.npu_dynamic_quant(rows)
    hidden = eagle_swiglu()(
        quantized,
        weight,
        scale,
        pertoken_scale=scales.reshape(-1).float().contiguous(),
        output_dtype=x.dtype,
        transpose_x2=True,
    )
    logger.info_once("EagleQuantBatchMatmulSwiglu active for VDN FC1")
    _record_eagle_engagement("qbmm_swiglu_fused")
    return hidden.reshape(*x.shape[:-1], hidden.shape[-1])


def record_eagle_qbmm_fallback(reason: str) -> None:
    logger.warning_once("VDN Eagle QBMM SwiGLU fell back to FC1 and SwiGLU: %s", reason)
    _record_eagle_engagement("qbmm_swiglu_fallback")
