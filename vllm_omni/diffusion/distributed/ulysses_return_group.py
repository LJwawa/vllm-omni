"""Optionally create dedicated HCCL return communicators during SP setup."""

import torch.distributed as dist


def create_ulysses_return_group(ulysses_group, cpu_world_group):
    """All world ranks call together, before entering the inference loop."""
    try:
        from torch_npu._C._distributed_c10d import ProcessGroupHCCL
    except ImportError:
        ProcessGroupHCCL = None
    supported = (
        dist.get_backend(ulysses_group) == "hccl"
        and ProcessGroupHCCL is not None
        and hasattr(ProcessGroupHCCL.Options(), "hccl_config")
    )
    local_ranks = tuple(dist.get_process_group_ranks(ulysses_group)) if supported else None
    memberships = [None] * dist.get_world_size(cpu_world_group)
    dist.all_gather_object(memberships, local_ranks, group=cpu_world_group)
    if None in memberships:
        return None
    companion = None
    for ranks in sorted(set(memberships)):
        if len(ranks) > 1:
            options = ProcessGroupHCCL.Options()
            options.hccl_config = {"hccl_op_expansion_mode": 2}
            group = dist.new_group(ranks=list(ranks), backend="hccl", pg_options=options)
            if ranks == local_ranks:
                companion = group
    return companion
