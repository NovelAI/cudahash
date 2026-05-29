#include <cstdint>
#include <string>
#include <cuda_runtime_api.h>
#include <nanobind/nanobind.h>

#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace nb = nanobind;

// Forward declarations for launch functions (defined in .cu files)
namespace cudahash {
cudaError_t blake3_hash_launch(cudaStream_t stream,
                        const uint8_t* data,
                        int64_t input_len,
                        int64_t num_inputs,
                        int64_t num_chunks,
                        uint32_t extra_flags,
                        uint32_t* chunk_cvs);

cudaError_t blake3_reduce_launch(cudaStream_t stream,
                          uint32_t* ping,
                          uint32_t* pong,
                          int64_t num_inputs,
                          int64_t num_chunks,
                          uint8_t* output);
} // namespace cudahash

namespace {

// The FFI implementation for blake3 hashing.
// Inputs:
//   data: [num_inputs, input_len] uint8  - raw input bytes (padded to uniform length)
// Outputs:
//   output: [num_inputs, 32] uint8       - 32-byte BLAKE3 hash per input
//   temp_a: [num_inputs, max_chunks, 8] uint32 - scratch buffer for chunk CVs / ping
//   temp_b: [num_inputs, max_chunks, 8] uint32 - scratch buffer for reduction / pong
ffi::Error blake3_hash_impl(
    cudaStream_t stream,
    ffi::Buffer<ffi::U8> data,
    ffi::Result<ffi::Buffer<ffi::U8>> output,
    ffi::Result<ffi::Buffer<ffi::U32>> temp_a,
    ffi::Result<ffi::Buffer<ffi::U32>> temp_b
) {
    auto data_dims = data.dimensions();
    if (data_dims.size() != 2) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "blake3_hash: data must be 2D [num_inputs, input_len]");
    }

    int64_t num_inputs = data_dims[0];
    int64_t input_len = data_dims[1];
    int64_t num_chunks = (input_len + 1023) / 1024;
    if (num_chunks == 0) num_chunks = 1;

    uint8_t* data_ptr = reinterpret_cast<uint8_t*>(data.untyped_data());
    uint8_t* out_ptr = reinterpret_cast<uint8_t*>(output->untyped_data());
    uint32_t* ping = reinterpret_cast<uint32_t*>(temp_a->untyped_data());
    uint32_t* pong = reinterpret_cast<uint32_t*>(temp_b->untyped_data());

    // Step 1: Hash all chunks in parallel
    // When there's only 1 chunk, it's the root — set ROOT flag on the last block
    uint32_t extra_flags = (num_chunks == 1) ? 0x08 : 0;  // ROOT = 1 << 3
    cudaError_t err = cudahash::blake3_hash_launch(
        stream, data_ptr, input_len, num_inputs, num_chunks, extra_flags, ping);
    if (err != cudaSuccess) {
        return ffi::Error(ffi::ErrorCode::kInternal,
                          std::string("blake3_hash: chunk hash launch failed: ")
                              + cudaGetErrorString(err));
    }

    // Step 2: Tree reduction to produce final hash
    err = cudahash::blake3_reduce_launch(stream, ping, pong, num_inputs, num_chunks, out_ptr);
    if (err != cudaSuccess) {
        return ffi::Error(ffi::ErrorCode::kInternal,
                          std::string("blake3_hash: reduce launch failed: ")
                              + cudaGetErrorString(err));
    }

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER(
    blake3_hash, blake3_hash_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::U8>>()       // data [num_inputs, input_len]
        .Ret<ffi::Buffer<ffi::U8>>()       // output [num_inputs, 32]
        .Ret<ffi::Buffer<ffi::U32>>()      // temp_a [num_inputs, max_chunks, 8]
        .Ret<ffi::Buffer<ffi::U32>>()      // temp_b [num_inputs, max_chunks, 8]
);

nb::dict FFIRegistrations() {
    nb::dict dict;
    dict["blake3_hash"] = nb::capsule(reinterpret_cast<void*>(blake3_hash));
    return dict;
}

NB_MODULE(cudahash_ffi, m) {
    m.doc() = "CUDA BLAKE3 hashing for JAX";
    m.def("get_ffi_registrations", &FFIRegistrations);
}

} // namespace
