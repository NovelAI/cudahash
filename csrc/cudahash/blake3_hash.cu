#include "blake3.cuh"
#include <cuda_runtime.h>

namespace cudahash {

// Each thread processes one chunk (1024 bytes) of one input.
// Grid: (num_chunks_per_input, num_inputs)
// Output: chunk_cvs[input_idx * num_chunks + chunk_idx] = 8 x uint32_t chaining value
__global__ void blake3_chunk_hash_kernel(
    const uint8_t* __restrict__ data,     // [num_inputs, input_len]
    int64_t input_len,                     // length of each input row in bytes
    int64_t num_inputs,
    int64_t num_chunks,                    // ceil(input_len / 1024)
    uint32_t extra_flags,                  // ROOT when num_chunks == 1
    uint32_t* __restrict__ chunk_cvs       // [num_inputs, num_chunks, 8]
) {
    int64_t chunk_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t input_idx = blockIdx.y;

    if (chunk_idx >= num_chunks || input_idx >= num_inputs) return;

    int64_t chunk_start = chunk_idx * BLAKE3_CHUNK_LEN;
    int64_t chunk_end = chunk_start + BLAKE3_CHUNK_LEN;
    if (chunk_end > input_len) chunk_end = input_len;
    int64_t chunk_bytes = chunk_end - chunk_start;
    if (chunk_bytes <= 0) {
        // This chunk is entirely past the end of the data — shouldn't happen
        // if num_chunks is computed correctly, but be safe
        uint32_t* out = chunk_cvs + (input_idx * num_chunks + chunk_idx) * 8;
        for (int i = 0; i < 8; i++) out[i] = blake3_iv(i);
        return;
    }

    const uint8_t* chunk_data = data + input_idx * input_len + chunk_start;

    // Initialize chaining value with IV
    uint32_t cv[8];
    for (int i = 0; i < 8; i++) cv[i] = blake3_iv(i);

    // Process blocks within this chunk (up to 16 blocks of 64 bytes each)
    int num_blocks = (int)((chunk_bytes + BLAKE3_BLOCK_LEN - 1) / BLAKE3_BLOCK_LEN);

    for (int block_i = 0; block_i < num_blocks; block_i++) {
        int64_t block_offset = block_i * BLAKE3_BLOCK_LEN;
        int valid_bytes = (int)(chunk_bytes - block_offset);
        if (valid_bytes > BLAKE3_BLOCK_LEN) valid_bytes = BLAKE3_BLOCK_LEN;

        uint32_t block_words[16];
        load_block_words(chunk_data + block_offset, block_words, valid_bytes);

        uint32_t flags = 0;
        if (block_i == 0) flags |= CHUNK_START;
        if (block_i == num_blocks - 1) flags |= CHUNK_END | extra_flags;

        uint32_t state[16];
        blake3_compress(cv, block_words, chunk_idx, (uint32_t)valid_bytes, flags, state);

        // New CV = first 8 words of output
        for (int i = 0; i < 8; i++) cv[i] = state[i];
    }

    // Write chaining value
    uint32_t* out = chunk_cvs + (input_idx * num_chunks + chunk_idx) * 8;
    for (int i = 0; i < 8; i++) out[i] = cv[i];
}

void blake3_hash_launch(cudaStream_t stream,
                        const uint8_t* data,
                        int64_t input_len,
                        int64_t num_inputs,
                        int64_t num_chunks,
                        uint32_t extra_flags,
                        uint32_t* chunk_cvs) {
    int threads = 256;
    dim3 grid(((int)num_chunks + threads - 1) / threads, (int)num_inputs);
    blake3_chunk_hash_kernel<<<grid, threads, 0, stream>>>(
        data, input_len, num_inputs, num_chunks, extra_flags, chunk_cvs);
}

} // namespace cudahash
