#pragma once

#include <cstdint>

namespace cudahash {

// BLAKE3 constants — use constexpr for host + inline device accessors
static constexpr int BLAKE3_KEY_LEN = 32;
static constexpr int BLAKE3_OUT_LEN = 32;
static constexpr int BLAKE3_BLOCK_LEN = 64;
static constexpr int BLAKE3_CHUNK_LEN = 1024;

// Domain separation flags
static constexpr uint32_t CHUNK_START = 1 << 0;
static constexpr uint32_t CHUNK_END   = 1 << 1;
static constexpr uint32_t PARENT      = 1 << 2;
static constexpr uint32_t ROOT        = 1 << 3;

// IV accessible from both host and device code
__device__ __host__ __forceinline__ uint32_t blake3_iv(int i) {
    constexpr uint32_t iv[8] = {
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
        0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
    };
    return iv[i];
}

// Message schedule accessible from device code without __constant__ linkage issues
__device__ __forceinline__ uint8_t msg_schedule(int round, int idx) {
    constexpr uint8_t sched[7][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
        {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
        {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
        {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
        {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
        {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
    };
    return sched[round][idx];
}

__device__ __forceinline__ uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

__device__ __forceinline__ void g(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
                                   uint32_t mx, uint32_t my) {
    a = a + b + mx;
    d = rotr32(d ^ a, 16);
    c = c + d;
    b = rotr32(b ^ c, 12);
    a = a + b + my;
    d = rotr32(d ^ a, 8);
    c = c + d;
    b = rotr32(b ^ c, 7);
}

__device__ __forceinline__ void round_fn(uint32_t state[16], const uint32_t msg[16], int round) {
    // Column step
    g(state[0], state[4], state[8],  state[12], msg[msg_schedule(round, 0)],  msg[msg_schedule(round, 1)]);
    g(state[1], state[5], state[9],  state[13], msg[msg_schedule(round, 2)],  msg[msg_schedule(round, 3)]);
    g(state[2], state[6], state[10], state[14], msg[msg_schedule(round, 4)],  msg[msg_schedule(round, 5)]);
    g(state[3], state[7], state[11], state[15], msg[msg_schedule(round, 6)],  msg[msg_schedule(round, 7)]);

    // Diagonal step
    g(state[0], state[5], state[10], state[15], msg[msg_schedule(round, 8)],  msg[msg_schedule(round, 9)]);
    g(state[1], state[6], state[11], state[12], msg[msg_schedule(round, 10)], msg[msg_schedule(round, 11)]);
    g(state[2], state[7], state[8],  state[13], msg[msg_schedule(round, 12)], msg[msg_schedule(round, 13)]);
    g(state[3], state[4], state[9],  state[14], msg[msg_schedule(round, 14)], msg[msg_schedule(round, 15)]);
}

// Compress a single block. Writes the full 16-word state into out_state.
// The caller picks either the first 8 words (chaining value) or XORs halves (output).
__device__ __forceinline__ void blake3_compress(const uint32_t cv[8],
                                const uint32_t block_words[16],
                                uint64_t counter,
                                uint32_t block_len,
                                uint32_t flags,
                                uint32_t out_state[16]) {
    out_state[0]  = cv[0];
    out_state[1]  = cv[1];
    out_state[2]  = cv[2];
    out_state[3]  = cv[3];
    out_state[4]  = cv[4];
    out_state[5]  = cv[5];
    out_state[6]  = cv[6];
    out_state[7]  = cv[7];
    out_state[8]  = blake3_iv(0);
    out_state[9]  = blake3_iv(1);
    out_state[10] = blake3_iv(2);
    out_state[11] = blake3_iv(3);
    out_state[12] = (uint32_t)counter;
    out_state[13] = (uint32_t)(counter >> 32);
    out_state[14] = block_len;
    out_state[15] = flags;

    for (int r = 0; r < 7; r++) {
        round_fn(out_state, block_words, r);
    }

    // XOR the two halves
    for (int i = 0; i < 8; i++) {
        out_state[i] ^= out_state[i + 8];
        out_state[i + 8] ^= cv[i];
    }
}

// Extract chaining value (first 8 words) from compress output
__device__ __forceinline__ void compress_to_cv(const uint32_t cv[8],
                                                const uint32_t block_words[16],
                                                uint64_t counter,
                                                uint32_t block_len,
                                                uint32_t flags,
                                                uint32_t out_cv[8]) {
    uint32_t state[16];
    blake3_compress(cv, block_words, counter, block_len, flags, state);
    for (int i = 0; i < 8; i++) {
        out_cv[i] = state[i];
    }
}

// Load a 64-byte block from raw bytes into 16 uint32_t words (little-endian)
__device__ __forceinline__ void load_block_words(const uint8_t* block, uint32_t words[16], int valid_bytes) {
    for (int i = 0; i < 16; i++) {
        int offset = i * 4;
        if (offset + 4 <= valid_bytes) {
            words[i] = (uint32_t)block[offset]
                     | ((uint32_t)block[offset + 1] << 8)
                     | ((uint32_t)block[offset + 2] << 16)
                     | ((uint32_t)block[offset + 3] << 24);
        } else if (offset < valid_bytes) {
            // Partial word — zero-pad
            words[i] = 0;
            for (int b = 0; b < valid_bytes - offset; b++) {
                words[i] |= (uint32_t)block[offset + b] << (8 * b);
            }
        } else {
            words[i] = 0;
        }
    }
}

} // namespace cudahash
