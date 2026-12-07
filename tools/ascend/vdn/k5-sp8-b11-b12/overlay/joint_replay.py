"""Compare only the selected native host backings using frozen DiT inputs."""

import json
import os
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist

from frame_reduce_arrivals import observe
import rsi_observe


ORDER = ("off", "on", "on", "off", "on", "off", "off", "on")


def compare(reference, value):
    differences = []
    for index, (before, after) in enumerate(zip(reference, value, strict=True)):
        assert before.shape == after.shape and before.dtype == after.dtype
        finite = bool(torch.isfinite(after).all().item())
        if not finite:
            raise ValueError(f"Non-finite frozen DiT output {index}")
        exact = bool(torch.equal(before.view(torch.uint8), after.view(torch.uint8)))
        if exact:
            differences.append({"exact": True, "max_abs": 0.0, "rms": 0.0})
        else:
            delta = before.float() - after.float()
            differences.append({"exact": False, "max_abs": delta.abs().amax().item(),
                                "rms": delta.square().mean().sqrt().item()})
    return differences


def install(model, device, offload):
    original = model.forward
    rank = dist.get_rank()
    ran = False

    def forward(*args, **kwargs):
        nonlocal ran
        if rsi_observe._current_step != 3 or not rsi_observe._control().get("verify_joint"):
            return original(*args, **kwargs)
        if ran:
            raise RuntimeError("Expected one DiT model invocation at denoise step 4")
        ran = True
        directory = Path(os.environ["K5_CAPTURE_CONTROL"]).parent / "frozen-step4"
        directory.mkdir(exist_ok=True)
        records = []
        reference = None
        adaln = None
        mode = "K5_SP8_TARGETED_H2D_QUEUE"
        saved_mode = os.environ.get(mode)
        try:
            for sample, arm in enumerate(ORDER):
                os.environ[mode] = "1" if arm == "on" else "0"
                sample_dir = directory / f"{sample:02d}-{arm}"
                sample_dir.mkdir(exist_ok=True)
                rsi_observe._adaln_start = None
                calls_before = rsi_observe._vdn_full_calls
                dist.barrier()
                torch.npu.synchronize(device)
                with observe(3, True, receipt_dir=sample_dir):
                    start = perf_counter_ns()
                    value = original(*args, **kwargs)
                    torch.npu.synchronize(device)
                    elapsed_ms = (perf_counter_ns() - start) / 1e6
                assert rsi_observe._vdn_full_calls - calls_before == 50
                if reference is None:
                    reference = value
                    adaln = rsi_observe._adaln_start
                accuracy = compare(reference, value)
                records.append({"arm": arm, "sample": sample, "wall_ms": elapsed_ms, "output": accuracy})
                del value
        finally:
            rsi_observe._adaln_start = adaln
            if saved_mode is None:
                os.environ.pop(mode, None)
            else:
                os.environ[mode] = saved_mode
        assert reference is not None
        (directory / f"rank{rank}.json").write_text(json.dumps(records, indent=2))
        return reference

    model.forward = forward
