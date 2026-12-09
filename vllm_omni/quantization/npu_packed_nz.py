# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend INT8 weight format conversion for layer prefetch."""

import torch

_FRACTAL_NZ = 29


def pack_nz_weight(weight: torch.Tensor) -> torch.Tensor:
    """Convert a prefetched INT8 matrix into a device-local FRACTAL_NZ tensor."""
    import torch_npu

    weight = torch_npu.npu_format_cast(weight.contiguous(), _FRACTAL_NZ)
    if torch_npu.get_npu_format(weight) != _FRACTAL_NZ or weight.storage_offset() != 0:
        raise RuntimeError("Ascend could not prepare an INT8 FRACTAL_NZ weight")
    return weight
