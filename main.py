import numpy as np
import jax
import jax.numpy as jnp
from cudahash import blake3_hash


def main():
    # Hash a batch of 4 inputs, each 2048 bytes (2 chunks each)
    data = jnp.zeros((4, 2048), dtype=jnp.uint8)
    hashes = blake3_hash(data)
    print(f"Input shape:  {data.shape}")
    print(f"Output shape: {hashes.shape}")
    print(f"Hash[0]: {bytes(np.array(hashes[0])).hex()}")

    # Single small input (< 1 chunk)
    small = jnp.array([ord(c) for c in "hello world"], dtype=jnp.uint8)
    h = blake3_hash(small)
    print(f"\nblake3('hello world') = {bytes(np.array(h)).hex()}")


if __name__ == "__main__":
    main()
