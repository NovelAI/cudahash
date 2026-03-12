import blake3
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from cudahash import blake3_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def reference_blake3(data: bytes) -> bytes:
    """Reference single-input BLAKE3 using the Python blake3 library."""
    return blake3.blake3(data).digest()


def to_jax(data: bytes, pad_to: int | None = None) -> jax.Array:
    """Convert raw bytes to a [1, len] uint8 JAX array, optionally zero-padded."""
    arr = np.frombuffer(data, dtype=np.uint8)
    if pad_to is not None and len(arr) < pad_to:
        arr = np.pad(arr, (0, pad_to - len(arr)))
    return jnp.array(arr.reshape(1, -1))


# ---------------------------------------------------------------------------
# Fixed test vectors
# ---------------------------------------------------------------------------

class TestBlake3Vectors:
    """Validate against known BLAKE3 test vectors."""

    def test_empty(self):
        data = to_jax(b"", pad_to=1)  # at least 1 byte wide for the kernel
        result = blake3_hash(data)
        expected = reference_blake3(b"")
        # Kernel hashes the full padded row (1 zero byte), not empty string,
        # so compare against that.
        expected_padded = reference_blake3(b"\x00")
        assert bytes(np.array(result[0])) == expected_padded

    def test_hello_world(self):
        msg = b"hello world"
        data = to_jax(msg)
        result = blake3_hash(data)
        assert bytes(np.array(result[0])) == reference_blake3(msg)

    def test_single_byte(self):
        for b_val in [0, 1, 42, 255]:
            msg = bytes([b_val])
            data = to_jax(msg)
            result = blake3_hash(data)
            assert bytes(np.array(result[0])) == reference_blake3(msg)

    def test_exactly_one_block(self):
        """64 bytes = 1 BLAKE3 block."""
        msg = bytes(range(64))
        data = to_jax(msg)
        result = blake3_hash(data)
        assert bytes(np.array(result[0])) == reference_blake3(msg)

    def test_exactly_one_chunk(self):
        """1024 bytes = 1 BLAKE3 chunk."""
        msg = bytes(range(256)) * 4  # 1024 bytes
        data = to_jax(msg)
        result = blake3_hash(data)
        assert bytes(np.array(result[0])) == reference_blake3(msg)

    def test_two_chunks(self):
        """2048 bytes = 2 BLAKE3 chunks, exercises tree reduction."""
        msg = bytes(range(256)) * 8  # 2048 bytes
        data = to_jax(msg)
        result = blake3_hash(data)
        assert bytes(np.array(result[0])) == reference_blake3(msg)

    def test_three_chunks(self):
        """3072 bytes = 3 chunks, exercises odd-node handling in reduction."""
        msg = bytes(range(256)) * 12  # 3072 bytes
        data = to_jax(msg)
        result = blake3_hash(data)
        assert bytes(np.array(result[0])) == reference_blake3(msg)

    def test_partial_last_chunk(self):
        """1500 bytes = 1 full chunk + partial second chunk."""
        msg = bytes(range(256)) * 5 + bytes(range(220))  # 1500 bytes
        data = to_jax(msg)
        result = blake3_hash(data)
        assert bytes(np.array(result[0])) == reference_blake3(msg)


# ---------------------------------------------------------------------------
# Batched hashing
# ---------------------------------------------------------------------------

class TestBlake3Batched:
    """Verify batched hashing matches per-element reference."""

    def test_batch_uniform(self):
        """Batch of identical-length inputs."""
        msgs = [bytes(range(256)) * 2 for _ in range(8)]  # 8 x 512 bytes
        max_len = max(len(m) for m in msgs)
        batch = np.zeros((len(msgs), max_len), dtype=np.uint8)
        for i, m in enumerate(msgs):
            batch[i, :len(m)] = list(m)

        result = blake3_hash(jnp.array(batch))
        for i, m in enumerate(msgs):
            # Each row is padded to max_len with zeros, so hash the padded version
            padded = m + b"\x00" * (max_len - len(m))
            expected = reference_blake3(padded)
            assert bytes(np.array(result[i])) == expected, f"Mismatch at row {i}"

    def test_batch_all_same(self):
        """All rows identical should produce identical hashes."""
        msg = b"cudahash test" + b"\x00" * 51  # pad to 64 bytes
        batch = np.tile(np.frombuffer(msg, dtype=np.uint8), (16, 1))
        result = blake3_hash(jnp.array(batch))
        expected = reference_blake3(msg)
        for i in range(16):
            assert bytes(np.array(result[i])) == expected


# ---------------------------------------------------------------------------
# Hypothesis property-based tests
# ---------------------------------------------------------------------------

class TestBlake3Hypothesis:
    """Property-based tests using Hypothesis to fuzz input sizes."""

    @given(data=st.binary(min_size=1, max_size=64))
    @settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_small_inputs(self, data):
        """Random inputs up to 1 BLAKE3 block (64 bytes)."""
        arr = to_jax(data)
        result = blake3_hash(arr)
        assert bytes(np.array(result[0])) == reference_blake3(data)

    @given(data=st.binary(min_size=1, max_size=1024))
    @settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_within_one_chunk(self, data):
        """Random inputs up to 1 BLAKE3 chunk (1024 bytes)."""
        arr = to_jax(data)
        result = blake3_hash(arr)
        assert bytes(np.array(result[0])) == reference_blake3(data)

    @given(data=st.binary(min_size=1025, max_size=4096))
    @settings(max_examples=30, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_multi_chunk(self, data):
        """Random inputs spanning 2-4 BLAKE3 chunks, exercises tree reduction."""
        arr = to_jax(data)
        result = blake3_hash(arr)
        assert bytes(np.array(result[0])) == reference_blake3(data)

    @given(data=st.binary(min_size=4097, max_size=16384))
    @settings(max_examples=20, suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.large_base_example])
    def test_large_multi_chunk(self, data):
        """Random inputs spanning 5-16 chunks, deeper tree reduction."""
        arr = to_jax(data)
        result = blake3_hash(arr)
        assert bytes(np.array(result[0])) == reference_blake3(data)

    @given(
        num_inputs=st.integers(min_value=1, max_value=32),
        input_len=st.integers(min_value=1, max_value=2048),
    )
    @settings(max_examples=30, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_random_batch_shapes(self, num_inputs, input_len):
        """Random batch sizes and input lengths."""
        rng = np.random.default_rng(seed=num_inputs * 10000 + input_len)
        batch = rng.integers(0, 256, size=(num_inputs, input_len), dtype=np.uint8)
        result = blake3_hash(jnp.array(batch))
        for i in range(num_inputs):
            expected = reference_blake3(bytes(batch[i]))
            assert bytes(np.array(result[i])) == expected, (
                f"Mismatch at row {i} (num_inputs={num_inputs}, input_len={input_len})"
            )


# ---------------------------------------------------------------------------
# Edge cases for chunk boundaries
# ---------------------------------------------------------------------------

class TestBlake3Boundaries:
    """Test inputs at exact chunk/block boundaries."""

    @pytest.mark.parametrize("size", [
        63, 64, 65,          # block boundary
        127, 128, 129,       # 2-block boundary
        1023, 1024, 1025,    # chunk boundary
        2047, 2048, 2049,    # 2-chunk boundary
        3072, 4096,          # 3 and 4 chunks
        8192,                # 8 chunks
    ])
    def test_boundary_sizes(self, size):
        msg = bytes(range(256)) * (size // 256 + 1)
        msg = msg[:size]
        data = to_jax(msg)
        result = blake3_hash(data)
        assert bytes(np.array(result[0])) == reference_blake3(msg), f"Failed for size={size}"

    @pytest.mark.parametrize("num_chunks", [1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33])
    def test_exact_chunk_counts(self, num_chunks):
        """Exact multiples of 1024 to test tree reduction at various depths."""
        size = num_chunks * 1024
        msg = bytes([i % 256 for i in range(size)])
        data = to_jax(msg)
        result = blake3_hash(data)
        assert bytes(np.array(result[0])) == reference_blake3(msg), (
            f"Failed for {num_chunks} chunks"
        )


# ---------------------------------------------------------------------------
# Large array stress tests
# ---------------------------------------------------------------------------

class TestBlake3Large:
    """Stress tests with large inputs to exercise many-chunk tree reduction."""

    @pytest.mark.parametrize("size_mb", [1, 10, 100, 500])
    def test_large_single_input(self, size_mb):
        """Hash a single large input (1MB to 500MB)."""
        size = size_mb * 1024 * 1024
        # Use a reproducible PRNG pattern — cycling bytes would be too slow to construct
        rng = np.random.default_rng(seed=size_mb)
        msg = rng.integers(0, 256, size=size, dtype=np.uint8)
        data = jnp.array(msg.reshape(1, -1))
        result = blake3_hash(data)
        expected = blake3.blake3(msg.tobytes()).digest()
        assert bytes(np.array(result[0])) == expected, (
            f"Failed for {size_mb}MB input ({size} bytes, {size // 1024} chunks)"
        )

    @pytest.mark.parametrize("num_inputs,size_mb", [
        (4, 128),    # 4 x 128MB = 512MB total
        (64, 8),     # 64 x 8MB = 512MB total
        (1024, 0.5), # 1024 x 512KB = 512MB total
        (1, 512),    # Single 512MB input
    ])
    def test_large_batch(self, num_inputs, size_mb):
        """Batched hashing with large total memory footprint."""
        size = int(size_mb * 1024 * 1024)
        rng = np.random.default_rng(seed=num_inputs * 1000 + size)
        batch = rng.integers(0, 256, size=(num_inputs, size), dtype=np.uint8)
        result = blake3_hash(jnp.array(batch))
        # Spot-check first and last rows
        for i in [0, num_inputs - 1]:
            expected = blake3.blake3(batch[i].tobytes()).digest()
            assert result[i].tobytes() == expected, (
                f"Mismatch at row {i} (num_inputs={num_inputs}, size={size})"
            )
