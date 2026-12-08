"""Pack the regular K5 W8A8 FFN1 weights directly into their execution layout."""

import ctypes
import os

import torch
import torch_npu

from queued_weight_h2d import _copy, copy_persistent_weight
from uniform_lo import UniformLO


FFN1 = ".mlp.fc1.w8_weight"
FRACTAL_NZ = 29


def pack_int8_weight(weight, *, transpose=False):
    """Return the physical INT8 FRACTAL_NZ byte order without padding."""
    k, n = weight.shape
    if transpose:
        if weight.dtype != torch.int8 or k % 32 or n % 16:
            raise ValueError(f"Unsupported transposed INT8 NZ shape: {weight.shape}, {weight.dtype}")
        return weight.view(k // 32, 32, n // 16, 16).permute(0, 2, 3, 1).contiguous().view_as(weight)
    if weight.dtype != torch.int8 or k % 16 or n % 32:
        raise ValueError(f"Unsupported unpadded INT8 NZ shape: {weight.shape}, {weight.dtype}")
    return weight.view(k // 16, 16, n // 32, 32).permute(2, 0, 1, 3).contiguous().view_as(weight)


def copy_nz_storage(destination, source):
    storage = destination.untyped_storage()
    if (torch_npu.get_npu_format(destination) != FRACTAL_NZ or storage.nbytes() != source.nbytes
            or storage.data_ptr() != destination.data_ptr()):
        raise ValueError("Prepacked FFN1 bytes do not match the destination's NZ storage")
    error = ctypes.create_string_buffer(1024)
    status = _copy(destination.data_ptr(), source.data_ptr(), source.nbytes, error, len(error))
    if status:
        raise RuntimeError(f"Queued FFN1 H2D failed ({status}): {error.value.decode(errors='replace')}")


class HostPackedFFN1LO(UniformLO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.layout_policy = os.environ["K5_FFN1_HOST_LAYOUT"]
        if self.layout_policy not in ("nd", "nz"):
            raise ValueError(f"Unknown K5 FFN1 host layout: {self.layout_policy}")
        self._nz_slots = None
        entries = []
        for block in self.blocks:
            entry, = (item for item in block["parameters"] if item["runtime_name"].endswith(FFN1))
            start = entry["buffer_offset"]
            k, n = entry["shape"]
            if (entry["dtype"] != "I8" or k % 16 or n % 32 or entry["bytes"] != k * n
                    or start % 512 or start <= 0 or start + k * n >= block["bytes"]):
                raise ValueError(f"Unsupported FFN1 layout metadata: {entry['runtime_name']}")
            entries.append(entry)
        shape, = {tuple(entry["shape"]) for entry in entries}
        self._ffn1 = entries
        self._ffn1_shape = shape

    def _pack_layer(self, index, payload):
        super()._pack_layer(index, payload)
        if self.layout_policy == "nz":
            entry = self._ffn1[index]
            with payload[entry["buffer_offset"]:entry["buffer_offset"] + entry["bytes"]] as region:
                weight = torch.frombuffer(region, dtype=torch.int8).view(self._ffn1_shape)
                weight.copy_(pack_int8_weight(weight))

    def activate(self):
        if self.executor is not None:
            return
        super().activate()
        if self.layout_policy == "nz":
            try:
                with self.copy_stream:
                    self._nz_slots = [torch_npu.empty_with_format(
                        self._ffn1_shape, dtype=torch.int8, device=self.device, acl_format=FRACTAL_NZ,
                    ) for _ in range(self.num_slots)]
            except BaseException:
                self.deactivate()
                raise

    def _copy_block_weights(self, index, slot, source):
        entry = self._ffn1[index]
        start = entry["buffer_offset"]
        end = start + entry["bytes"]
        host = source.view(torch.int8)
        device = self.gpu_slots[slot].view(torch.int8)
        copy_persistent_weight(device[:start], host[:start])
        if self._nz_slots is not None:
            copy_nz_storage(self._nz_slots[slot], host[start:end])
        else:
            copy_persistent_weight(device[start:end], host[start:end])
        copy_persistent_weight(device[end:host.numel()], host[end:])

    def _block_tensor(self, entry, slot):
        if self._nz_slots is not None and entry["runtime_name"].endswith(FFN1):
            return self._nz_slots[slot]
        return super()._block_tensor(entry, slot)

    def park_device(self):
        try:
            super().park_device()
        finally:
            self._nz_slots = None

    def deactivate(self):
        try:
            super().deactivate()
        finally:
            self._nz_slots = None
