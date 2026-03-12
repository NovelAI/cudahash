"""Benchmark cudahash blake3 throughput across various input sizes."""

import time
import jax
import jax.numpy as jnp
from cudahash import blake3_hash


SIZES = [
    (1, "1 B"),
    (64, "64 B"),
    (1024, "1 KB"),
    (4 * 1024, "4 KB"),
    (64 * 1024, "64 KB"),
    (1024 * 1024, "1 MB"),
    (16 * 1024 * 1024, "16 MB"),
    (64 * 1024 * 1024, "64 MB"),
    (128 * 1024 * 1024, "128 MB"),
    (256 * 1024 * 1024, "256 MB"),
    (512 * 1024 * 1024, "512 MB"),
]

WARMUP_ITERS = 3
BENCH_ITERS = 10


def benchmark():
    print(f"{'Size':>10s}  {'Throughput':>12s}  {'Time/iter':>12s}  {'Warmup max':>12s}")
    print("-" * 54)

    for nbytes, label in SIZES:
        data = jnp.zeros((1, nbytes), dtype=jnp.uint8)

        # warmup (includes JIT compilation on first call)
        warmup_max = 0.0
        for _ in range(WARMUP_ITERS):
            tw0 = time.monotonic()
            h = blake3_hash(data)
            h.block_until_ready()
            warmup_max = max(warmup_max, time.monotonic() - tw0)

        # timed iterations
        t0 = time.monotonic()
        for _ in range(BENCH_ITERS):
            h = blake3_hash(data)
            h.block_until_ready()
        elapsed = time.monotonic() - t0

        avg = elapsed / BENCH_ITERS
        throughput = nbytes / avg / 1e9  # GB/s
        print(f"{label:>10s}  {throughput:>10.3f} GB/s  {avg*1e3:>9.3f} ms  {warmup_max*1e3:>9.3f} ms")


if __name__ == "__main__":
    benchmark()
