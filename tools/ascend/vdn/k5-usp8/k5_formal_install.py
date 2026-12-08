"""Install the uniform LO policy on the existing K5 SP8 formal service."""

import os
from functools import wraps
from pathlib import Path

import torch.distributed as dist
import torch_npu

from check_dit_lo import attach_offload
from host_packed_projections import HostPackedProjectionsLO
from prepare_weights import ADAPTER, BASE
from same_service_control import request_features
from vdn_lo import branch_sources, indexed_sources
from vdn_w8a8 import enable_w8a8


def _wrap_w8a8_mlp(mlp):
    from mindiesd.layers._custom_ops import eagle_quant_batch_matmul_swiglu

    @wraps(mlp.forward)
    def forward(x):
        if x.numel() == 0:
            return x

        fc1 = mlp.fc1
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        values, scales = torch_npu.npu_dynamic_quant(rows)
        hidden = eagle_quant_batch_matmul_swiglu(
            values,
            fc1.w8_weight,
            fc1.w8_scale,
            pertoken_scale=scales,
            output_dtype=x.dtype,
            transpose_x2=True,
        )
        return mlp.fc2(hidden.reshape(*x.shape[:-1], hidden.shape[-1]))[0]

    return forward


def install(model, checkpoint, device):
    if Path(checkpoint.root).resolve() != ADAPTER.resolve():
        raise ValueError("K5 prebuilt overlay belongs to a different VDN adapter")
    work = ADAPTER.parents[2] / "K5-sp8"
    fused = work / "bake-full-01/fused"
    branch = ADAPTER / "linear_branch/model.safetensors"
    quant = work / "bake-w8a8-01/weights"
    fused_names, _ = indexed_sources(fused)
    branch_names, _ = branch_sources(branch)
    if set(checkpoint._loras) - fused_names.keys():
        raise ValueError("K5 overlay must cover every adapter target")
    if set(branch_names) != model.vdn_parameter_names():
        raise ValueError("K5 linear branch weights do not match the service model")
    enable_w8a8(model)
    eagle_swiglu = os.environ.get("K5_EAGLE_W8A8_SWIGLU") == "1"
    if eagle_swiglu:
        for block in model.blocks:
            block.mlp.forward = _wrap_w8a8_mlp(block.mlp)

    placement = os.environ["K5_CACHE_PLACEMENT"]
    if placement != "all" or len(model.blocks) != 50:
        raise ValueError(f"Expected full prefetch of 50 DiT blocks: {placement}, {len(model.blocks)}")
    slots = int(os.environ["K5_LO_SLOTS"])
    if slots not in (2, 3):
        raise ValueError(f"Unsupported number of reusable K5 weight slots: {slots}")
    offload = HostPackedProjectionsLO(
        model, BASE, fused, branch, device, w8a8=quant, num_slots=slots, transpose_ffn1=eagle_swiglu,
    )
    rank = dist.get_rank()
    print(f"K5_RESIDENT rank={rank} placement={placement} n=0 bytes=0 lo={list(range(len(model.blocks)))}",
          flush=True)
    attach_offload(model, offload)
    model.post_load_weights()
    offload.prepare_pinned_sources(range(len(model.blocks)))
    names = {*dict(model.named_parameters()), *dict(model.named_buffers())}
    checkpoint._loras.clear()
    print(f"K5_PROFILE_READY rank={rank} sp=8 tp=1 w8a8=1 adaln=runtime blocks={len(model.blocks)}", flush=True)
    return names, offload


_install = install


def install(model, checkpoint, device):
    installed = _install(model, checkpoint, device)
    model_forward = model.forward

    @wraps(model_forward)
    def forward_with_feature_options(*args, **kwargs):
        from rsi_observe import _control

        with request_features(_control().get("framework_options")):
            return model_forward(*args, **kwargs)

    model.forward = forward_with_feature_options
    return installed
