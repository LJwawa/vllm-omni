"""Pack K5's SP8 weights once in shared host memory and use them directly for H2D."""

import ctypes
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import time

import torch
import torch.distributed as dist

from vdn_lo_pinned import PinnedHostStaging


class SharedPinnedHostStaging(PinnedHostStaging):
    """Keep one shared CPU payload and register its mapping in each rank."""

    _mapping = None
    _registration = None

    def prepare_pinned_sources(self, offload_order):
        if self.pinned_sources is not None:
            return
        indexes = tuple(offload_order)
        if indexes != tuple(range(50)) or len(self.blocks) != 50:
            raise ValueError("Shared CPU prefetch requires all 50 DiT blocks")

        offsets = {}
        payload_bytes = 0
        for index in indexes:
            offsets[index] = payload_bytes
            payload_bytes += self.blocks[index]["bytes"]
        mapped_bytes = math.ceil(payload_bytes / mmap.PAGESIZE) * mmap.PAGESIZE
        rank, world = dist.get_rank(), dist.get_world_size()
        attempt = os.environ["K5_CAPTURE_ATTEMPT"]
        if re.fullmatch(r"K5-formal-api-step4-[0-9]+", attempt) is None:
            raise ValueError(f"Invalid capture attempt: {attempt}")
        path = Path("/dev/shm") / f"codex-{attempt}-packed-dit"
        started = time.perf_counter()

        if rank == 0:
            available = next(
                int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
            if available < mapped_bytes + 128 * 1024**3 or shutil.disk_usage(path.parent).free < mapped_bytes:
                raise RuntimeError(f"Insufficient host memory for {mapped_bytes} shared pinned bytes")
            with path.open("xb") as file:
                os.fchmod(file.fileno(), 0o600)
                file.truncate(mapped_bytes)
        dist.barrier()
        with path.open("r+b") as file:
            self._mapping = mmap.mmap(file.fileno(), mapped_bytes, access=mmap.ACCESS_WRITE)
        dist.barrier()
        if rank == 0:
            path.unlink()

        try:
            saved_stats = self.stats.copy()
            # All eight ranks have the same SP8 weights. Pack each layer once.
            with memoryview(self._mapping) as payload:
                for index in indexes[rank::world]:
                    for entry in self.blocks[index]["parameters"]:
                        row_bytes = math.prod(entry["shape"][1:]) * 2
                        for source in entry["sources"]:
                            start = offsets[index] + entry["buffer_offset"] + source["concat_offset"] * row_bytes
                            self._read_into(source, payload[start : start + source["bytes"]])
            read_bytes = self.stats["bytes_read"] - saved_stats["bytes_read"]
            self.stats.update(saved_stats)
            # The FileIO handles used for packing are no longer needed.
            for handle in self.handles.values():
                handle.close()
            self.handles.clear()
            dist.barrier()

            acl = ctypes.CDLL("libascendcl.so")
            acl.aclrtHostRegisterV2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
            acl.aclrtHostRegisterV2.restype = ctypes.c_int
            acl.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
            acl.aclrtHostUnregister.restype = ctypes.c_int
            address = ctypes.addressof(ctypes.c_char.from_buffer(self._mapping))
            acl_host_reg_pinned = 0x10000000
            error = acl.aclrtHostRegisterV2(address, mapped_bytes, acl_host_reg_pinned)
            if error:
                raise RuntimeError(f"aclrtHostRegisterV2 failed on rank {rank}: {error}")
            self._registration = (acl, address)
            self.pinned_sources = {
                index: torch.frombuffer(
                    self._mapping, dtype=torch.bfloat16, count=self.blocks[index]["bytes"] // 2,
                    offset=offsets[index],
                )
                for index in indexes
            }
            print(
                f"K5_SHARED_PINNED_READY rank={rank} bytes={payload_bytes} payload_bytes={read_bytes} "
                f"blocks={len(indexes)} seconds={time.perf_counter() - started:.6f}", flush=True,
            )
        except BaseException:
            self._release_packed_weights()
            raise

    def _release_packed_weights(self):
        self.pinned_sources = None
        if self._registration is not None:
            acl, address = self._registration
            error = acl.aclrtHostUnregister(address)
            if error:
                raise RuntimeError(f"aclrtHostUnregister failed: {error}")
            self._registration = None
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None

    def deactivate(self):
        super().deactivate()
        self._release_packed_weights()
