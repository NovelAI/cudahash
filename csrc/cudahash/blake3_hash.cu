#include "blake3.cuh"
#include <cuda_runtime.h>

namespace cudahash {

// Each thread processes one chunk (1024 bytes) of one input.
// Grid: (chunk blocks, num_inputs) — but both dimensions are clamped to the
// CUDA grid limits and covered by grid-stride loops, so any num_inputs /
// num_chunks is handled regardless of the 65535 gridDim.y cap.
// Output: chunk_cvs[input_idx * num_chunks + chunk_idx] = 8 x uint32_t chaining value
__global__ void blake3_chunk_hash_kernel(
    const uint8_t* __restrict__ data,     // [num_inputs, input_len]
    int64_t input_len,                     // length of each input row in bytes
    int64_t num_inputs,
    int64_t num_chunks,                    // ceil(input_len / 1024)
    uint32_t extra_flags,                  // ROOT when num_chunks == 1
    uint32_t* __restrict__ chunk_cvs       // [num_inputs, num_chunks, 8]
) {
    int64_t chunk_stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t input_idx = blockIdx.y; input_idx < num_inputs; input_idx += gridDim.y) {
        for (int64_t chunk_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             chunk_idx < num_chunks;
             chunk_idx += chunk_stride) {

            int64_t chunk_start = chunk_idx * BLAKE3_CHUNK_LEN;
            int64_t chunk_end = chunk_start + BLAKE3_CHUNK_LEN;
            if (chunk_end > input_len) chunk_end = input_len;
            int64_t chunk_bytes = chunk_end - chunk_start;
            // chunk_bytes is only 0 for an empty input (input_len == 0); a
            // negative value can't occur for a correctly computed num_chunks,
            // but clamp defensively so the empty-block path below is taken.
            if (chunk_bytes < 0) chunk_bytes = 0;

            const uint8_t* chunk_data = data + input_idx * input_len + chunk_start;

            // Initialize chaining value with IV
            uint32_t cv[8];
            for (int i = 0; i < 8; i++) cv[i] = blake3_iv(i);

            // Process blocks within this chunk (up to 16 blocks of 64 bytes each).
            // An empty input still compresses a single empty block, matching the
            // BLAKE3 spec (block_len 0, CHUNK_START|CHUNK_END|ROOT).
            int num_blocks = (int)((chunk_bytes + BLAKE3_BLOCK_LEN - 1) / BLAKE3_BLOCK_LEN);
            if (num_blocks == 0) num_blocks = 1;

            for (int block_i = 0; block_i < num_blocks; block_i++) {
                int64_t block_offset = (int64_t)block_i * BLAKE3_BLOCK_LEN;
                int valid_bytes = (int)(chunk_bytes - block_offset);
                if (valid_bytes < 0) valid_bytes = 0;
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
    }
}

// gridDim.x maxes at 2^31-1, gridDim.y/z at 65535. Clamp both and let the
// kernels' grid-stride loops cover anything larger.
static constexpr int64_t MAX_GRID_X = 2147483647LL;
static constexpr int64_t MAX_GRID_Y = 65535LL;

static inline unsigned int clamp_grid(int64_t want, int64_t cap) {
    if (want < 1) return 1u;
    if (want > cap) return (unsigned int)cap;
    return (unsigned int)want;
}

cudaError_t blake3_hash_launch(cudaStream_t stream,
                        const uint8_t* data,
                        int64_t input_len,
                        int64_t num_inputs,
                        int64_t num_chunks,
                        uint32_t extra_flags,
                        uint32_t* chunk_cvs) {
    if (num_inputs <= 0 || num_chunks <= 0) return cudaSuccess;
    int threads = 256;
    int64_t blocks_x = (num_chunks + threads - 1) / threads;
    dim3 grid(clamp_grid(blocks_x, MAX_GRID_X), clamp_grid(num_inputs, MAX_GRID_Y));
    blake3_chunk_hash_kernel<<<grid, threads, 0, stream>>>(
        data, input_len, num_inputs, num_chunks, extra_flags, chunk_cvs);
    return cudaGetLastError();
}

} // namespace cudahash
