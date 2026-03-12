#include "blake3.cuh"
#include <cuda_runtime.h>

namespace cudahash {

// Tree reduction kernel: merge pairs of chaining values into parent nodes.
// Each thread merges one pair: cvs[2*i] and cvs[2*i+1] -> out[i]
// For the final root node (when num_nodes == 2 and it's the last level),
// the caller sets the ROOT flag.
__global__ void blake3_reduce_kernel(
    const uint32_t* __restrict__ in_cvs,   // [num_inputs, num_nodes, 8]
    uint32_t* __restrict__ out_cvs,         // [num_inputs, (num_nodes+1)/2, 8]
    int64_t num_inputs,
    int64_t num_nodes,                      // number of input CVs per input
    uint32_t extra_flags                    // ROOT flag on last reduction
) {
    int64_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t input_idx = blockIdx.y;

    int64_t num_pairs = num_nodes / 2;
    if (pair_idx >= num_pairs || input_idx >= num_inputs) return;

    const uint32_t* left  = in_cvs + (input_idx * num_nodes + pair_idx * 2) * 8;
    const uint32_t* right = in_cvs + (input_idx * num_nodes + pair_idx * 2 + 1) * 8;

    // Parent block = left_cv || right_cv (64 bytes = 16 words)
    uint32_t block_words[16];
    for (int i = 0; i < 8; i++) block_words[i] = left[i];
    for (int i = 0; i < 8; i++) block_words[8 + i] = right[i];

    uint32_t flags = PARENT | extra_flags;

    uint32_t cv[8];
    for (int i = 0; i < 8; i++) cv[i] = blake3_iv(i);

    uint32_t state[16];
    blake3_compress(cv, block_words, 0, BLAKE3_BLOCK_LEN, flags, state);

    uint32_t* out = out_cvs + (input_idx * num_pairs + pair_idx) * 8;
    for (int i = 0; i < 8; i++) out[i] = state[i];
}

// Handle the odd-one-out: if num_nodes is odd, copy the last CV through
__global__ void blake3_copy_odd_kernel(
    const uint32_t* __restrict__ in_cvs,
    uint32_t* __restrict__ out_cvs,
    int64_t num_inputs,
    int64_t num_nodes_in,
    int64_t num_nodes_out
) {
    int64_t input_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (input_idx >= num_inputs) return;

    // Copy last input CV to last output position
    const uint32_t* src = in_cvs + (input_idx * num_nodes_in + num_nodes_in - 1) * 8;
    uint32_t* dst = out_cvs + (input_idx * num_nodes_out + num_nodes_out - 1) * 8;
    for (int i = 0; i < 8; i++) dst[i] = src[i];
}

// Special kernel for single-chunk inputs: finalize the chunk CV into root hash.
// When there's only 1 chunk, the chunk hash IS the root hash already
// (the chunk compress already produced the final CV with CHUNK_START|CHUNK_END).
// We just need to copy the 8 uint32 words as 32 bytes to the output.
__global__ void blake3_single_chunk_finalize_kernel(
    const uint32_t* __restrict__ chunk_cvs, // [num_inputs, 1, 8]
    uint8_t* __restrict__ output,            // [num_inputs, 32]
    int64_t num_inputs
) {
    int64_t input_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (input_idx >= num_inputs) return;

    const uint32_t* cv = chunk_cvs + input_idx * 8;
    uint8_t* out = output + input_idx * 32;

    for (int i = 0; i < 8; i++) {
        uint32_t w = cv[i];
        out[i * 4 + 0] = (uint8_t)(w);
        out[i * 4 + 1] = (uint8_t)(w >> 8);
        out[i * 4 + 2] = (uint8_t)(w >> 16);
        out[i * 4 + 3] = (uint8_t)(w >> 24);
    }
}

// Convert final root CVs (uint32[8]) to bytes (uint8[32]), little-endian
__global__ void blake3_cv_to_bytes_kernel(
    const uint32_t* __restrict__ root_cvs,  // [num_inputs, 8]
    uint8_t* __restrict__ output,            // [num_inputs, 32]
    int64_t num_inputs
) {
    int64_t input_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (input_idx >= num_inputs) return;

    const uint32_t* cv = root_cvs + input_idx * 8;
    uint8_t* out = output + input_idx * 32;

    for (int i = 0; i < 8; i++) {
        uint32_t w = cv[i];
        out[i * 4 + 0] = (uint8_t)(w);
        out[i * 4 + 1] = (uint8_t)(w >> 8);
        out[i * 4 + 2] = (uint8_t)(w >> 16);
        out[i * 4 + 3] = (uint8_t)(w >> 24);
    }
}

void blake3_reduce_launch(cudaStream_t stream,
                          uint32_t* ping,       // temp buffer A: [num_inputs, num_chunks, 8]
                          uint32_t* pong,       // temp buffer B: same size
                          int64_t num_inputs,
                          int64_t num_chunks,
                          uint8_t* output) {
    if (num_chunks == 1) {
        // Single chunk: just convert to bytes
        int threads = 256;
        int blocks = ((int)num_inputs + threads - 1) / threads;
        blake3_single_chunk_finalize_kernel<<<blocks, threads, 0, stream>>>(
            ping, output, num_inputs);
        return;
    }

    // Iterative tree reduction using ping-pong buffers
    uint32_t* src = ping;
    uint32_t* dst = pong;
    int64_t num_nodes = num_chunks;

    while (num_nodes > 1) {
        int64_t num_pairs = num_nodes / 2;
        int64_t num_out = (num_nodes + 1) / 2; // pairs + possible odd leftover
        bool is_final = (num_out == 1);
        uint32_t extra_flags = is_final ? ROOT : 0;

        int threads = 256;
        dim3 grid(((int)num_pairs + threads - 1) / threads, (int)num_inputs);
        blake3_reduce_kernel<<<grid, threads, 0, stream>>>(
            src, dst, num_inputs, num_nodes, extra_flags);

        // Handle odd node
        if (num_nodes % 2 == 1) {
            int copy_threads = 256;
            int copy_blocks = ((int)num_inputs + copy_threads - 1) / copy_threads;
            blake3_copy_odd_kernel<<<copy_blocks, copy_threads, 0, stream>>>(
                src, dst, num_inputs, num_nodes, num_out);
        }

        // Swap buffers
        uint32_t* tmp = src;
        src = dst;
        dst = tmp;
        num_nodes = num_out;
    }

    // Convert final root CVs to output bytes
    {
        int threads = 256;
        int blocks = ((int)num_inputs + threads - 1) / threads;
        blake3_cv_to_bytes_kernel<<<blocks, threads, 0, stream>>>(
            src, output, num_inputs);
    }
}

} // namespace cudahash
