"""Prepare W8A8 projection layouts once in the pinned layer cache."""

import os

import torch
import torch_npu

from ffn1_host_nz import FRACTAL_NZ, copy_nz_storage, pack_int8_weight
from queued_weight_h2d import copy_persistent_weight
from uniform_lo import UniformLO


PROJECTIONS = {
    "ffn1": ".mlp.fc1.w8_weight",
    "ffn2": ".mlp.fc2.w8_weight",
    "qkv": ".attn.qkv_proj.w8_weight",
    "out": ".attn.out_proj.w8_weight",
}


def copy_spans(block, suffixes):
    """Build ordered spans for contiguous bytes and prepacked weights."""
    entries = []
    for suffix in suffixes:
        entry, = (entry for entry in block["parameters"] if entry["runtime_name"].endswith(suffix))
        start = entry["buffer_offset"]
        k, n = entry["shape"]
        if entry["dtype"] != "I8" or k % 16 or n % 32 or entry["bytes"] != k * n or start % 512:
            raise ValueError(f"Unsupported NZ layout metadata: {entry['runtime_name']}")
        entries.append((start, start + entry["bytes"], suffix, (k, n)))

    spans = []
    cursor = 0
    for start, end, suffix, shape in sorted(entries):
        if start < cursor or end > block["bytes"]:
            raise ValueError(f"Invalid packed projection span: {suffix}")
        if start > cursor:
            spans.append((cursor, start, None, None))
        spans.append((start, end, suffix, shape))
        cursor = end
    if cursor < block["bytes"]:
        spans.append((cursor, block["bytes"], None, None))
    return tuple(spans)


class HostPackedProjectionsLO(UniformLO):
    def __init__(self, *args, transpose_ffn1=False, **kwargs):
        super().__init__(*args, **kwargs)
        layout = os.environ["K5_HOST_PACKED_PROJECTIONS"]
        requested = layout.split(",")
        if not layout or len(set(requested)) != len(requested) or set(requested) - PROJECTIONS.keys():
            raise ValueError(f"Invalid K5 host projection list: {layout}")
        self._nz_suffixes = tuple(PROJECTIONS[name] for name in requested)
        self._transposed_suffix = PROJECTIONS["ffn1"] if transpose_ffn1 else None
        if transpose_ffn1 and self._transposed_suffix not in self._nz_suffixes:
            raise ValueError("Eagle W8A8 SwiGLU requires host-packed FFN1 weights")
        self._spans = [copy_spans(block, self._nz_suffixes) for block in self.blocks]
        self._shapes = {}
        for spans in self._spans:
            for _, _, suffix, shape in spans:
                if suffix is not None:
                    slot_shape = shape[::-1] if suffix == self._transposed_suffix else shape
                    if self._shapes.setdefault(suffix, slot_shape) != slot_shape:
                        raise ValueError(f"K5 projection shape changed between layers: {suffix}")
        self._nz_slots = {}
        self._slot_views = {}

    def _pack_layer(self, index, payload):
        super()._pack_layer(index, payload)
        for start, end, suffix, shape in self._spans[index]:
            if suffix is not None:
                with payload[start:end] as region:
                    weight = torch.frombuffer(region, dtype=torch.int8).view(shape)
                    weight.copy_(pack_int8_weight(weight, transpose=suffix == self._transposed_suffix))

    def activate(self):
        if self.executor is not None:
            return
        super().activate()
        try:
            with self.copy_stream:
                self._nz_slots = {
                    suffix: [
                        torch_npu.empty_with_format(shape, dtype=torch.int8, device=self.device, acl_format=FRACTAL_NZ)
                        for _ in range(self.num_slots)
                    ]
                    for suffix, shape in self._shapes.items()
                }
            if os.environ.get("K5_CACHE_LO_VIEWS") == "1":
                views = {}
                for index, block in enumerate(self.blocks):
                    slot = index % self.num_slots
                    for entry in block["parameters"]:
                        key = (entry["runtime_name"], slot)
                        views[key] = self._block_tensor(entry, slot)
                self._slot_views = views
        except BaseException:
            self.deactivate()
            raise

    def _copy_block_weights(self, index, slot, source):
        host = source.view(torch.int8)
        device = self.gpu_slots[slot].view(torch.int8)
        for start, end, suffix, _ in self._spans[index]:
            if suffix is None:
                copy_persistent_weight(device[start:end], host[start:end])
            else:
                copy_nz_storage(self._nz_slots[suffix][slot], host[start:end])

    def _block_tensor(self, entry, slot):
        name = entry["runtime_name"]
        cached = self._slot_views.get((name, slot))
        if cached is not None:
            return cached
        for suffix, slots in self._nz_slots.items():
            if name.endswith(suffix):
                return slots[slot]
        return super()._block_tensor(entry, slot)

    def park_device(self):
        try:
            super().park_device()
        finally:
            self._slot_views.clear()
            self._nz_slots.clear()

    def deactivate(self):
        try:
            super().deactivate()
        finally:
            self._slot_views.clear()
            self._nz_slots.clear()
