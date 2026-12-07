import ctypes
from pathlib import Path

_library = ctypes.CDLL(str(Path(__file__).with_name("libweight_copy_probe.so")))
_copy = _library.submit_owned_host_copy
_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
_copy.restype = ctypes.c_int
_classify = _library.classify_host_pointer
_classify.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
_classify.restype = ctypes.c_int


def verify_persistent_sources(sources):
    if set(sources) != set(range(50)):
        raise ValueError("Expected 50 immutable packed host weights")
    for index, source in sources.items():
        location = ctypes.c_int(-1)
        status = _classify(source.data_ptr(), ctypes.byref(location))
        if status or location.value != 0 or not source.is_contiguous() or source.device.type != "cpu":
            raise ValueError(f"Block {index + 1} has an incompatible H2D source: {status}, {location.value}")
    return len(sources)


def copy_persistent_weight(destination, source):
    if destination.device.type != "npu" or not destination.is_contiguous() or destination.shape != source.shape:
        raise ValueError("Expected a contiguous NPU slot view matching the packed host weight")
    if destination.dtype != source.dtype:
        raise ValueError("Packed host weights and NPU slot must have matching dtypes")
    # The offloader owns both buffers through stream completion. The same
    # copy stream still waits for the previous slot use and records readiness.
    error = ctypes.create_string_buffer(1024)
    status = _copy(destination.data_ptr(), source.data_ptr(), source.nbytes, error, len(error))
    if status:
        raise RuntimeError(f"Queued H2D failed ({status}): {error.value.decode(errors='replace')}")
