#include <cstddef>
#include <cstdio>
#include <exception>

#include <acl/acl_rt.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" int submit_owned_host_copy(
    void* dst, void* src, std::size_t bytes, char* error, std::size_t error_capacity) {
    if (dst == nullptr || src == nullptr || bytes == 0) {
        return -1;
    }
    try {
        // Both buffers remain owned through completion. The torch_npu queue
        // orders this copy with wait and record events on the current stream.
        auto stream = c10_npu::getCurrentNPUStream();
        auto native_stream = stream.stream(false);
        if (native_stream == nullptr) {
            return -1;
        }
        const auto copy = [dst, src, bytes, native_stream]() {
            return aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE, native_stream);
        };
        at_npu::native::OpCommand::RunOpApiV3("K5PersistentHostH2D", copy, false, &stream);
        return ACL_ERROR_NONE;
    } catch (const std::exception& exception) {
        std::snprintf(error, error_capacity, "%s", exception.what());
        return -2;
    }
}

extern "C" int classify_host_pointer(void* src, int* location) {
    aclrtPtrAttributes attributes{};
    const int error = aclrtPointerGetAttributes(src, &attributes);
    if (error == ACL_ERROR_NONE) {
        *location = attributes.location.type;
    }
    return error;
}
