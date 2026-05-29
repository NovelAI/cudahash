"""Regression repros for critical bugs found during code review.

Each test here is written to FAIL on the current (buggy) code and PASS once the
corresponding bug is fixed. They are intentionally isolated from the main suite
so the impact of each bug is easy to see.

Bug numbers match the review writeup:
  #1  Tree-reduction stride bug: blake3_reduce_kernel writes pairs at stride
      `num_pairs` but every consumer reads at stride `num_out = (n+1)/2`. For
      batched inputs (num_inputs > 1) whose reduction tree has any ODD
      intermediate level (i.e. num_chunks not a power of two, > 2 chunks), this
      reads uninitialized scratch slots and clobbers written ones -> wrong hash.
  #2  gridDim.y == num_inputs exceeds the CUDA 65535 limit -> launch failure /
      wrong output for large batches.
  #3  No cudaGetLastError after launches -> #2 surfaces late or silently.
  #4  (int) truncation of num_chunks/num_inputs in grid math (not runnable).
  #5  input_len == 0 produces an IV-based hash instead of the empty-string hash.
"""

import blake3
import jax.numpy as jnp
import numpy as np
import pytest

from cudahash import blake3_hash


def reference_blake3(data: bytes) -> bytes:
    return blake3.blake3(data).digest()


# ---------------------------------------------------------------------------
# Bug #1 — tree-reduction stride bug (batched, non-power-of-2 chunk counts)
# ---------------------------------------------------------------------------

class TestBug1ReduceStride:
    """Batched inputs with an odd intermediate reduction level hash wrong.

    The single-input equivalents (test_blake3.py::test_three_chunks etc.) pass,
    because input_idx == 0 makes the per-input stride multiply 0 — so the bug is
    invisible until num_inputs > 1.
    """

    @pytest.mark.parametrize("num_inputs,num_chunks", [
        (2, 3),   # level0 = 3 nodes (odd)
        (4, 3),   # multiple rows affected
        (2, 5),   # level1 = 3 nodes (odd)
        (2, 6),   # level1 = 3 nodes (odd)
        (2, 7),   # level0 = 7 nodes (odd)
        (3, 7),
    ])
    def test_batched_odd_level(self, num_inputs, num_chunks):
        size = num_chunks * 1024  # exact chunk multiple
        rng = np.random.default_rng(seed=num_inputs * 100 + num_chunks)
        batch = rng.integers(0, 256, size=(num_inputs, size), dtype=np.uint8)

        result = np.array(blake3_hash(jnp.array(batch)))

        mismatches = []
        for i in range(num_inputs):
            expected = reference_blake3(bytes(batch[i]))
            if result[i].tobytes() != expected:
                mismatches.append(i)
        assert not mismatches, (
            f"rows {mismatches} hashed wrong "
            f"(num_inputs={num_inputs}, num_chunks={num_chunks}); "
            f"row 0 is correct because its stride offset is 0"
        )

    def test_minimal_repro(self):
        """Smallest clear repro: 2 inputs, 3 chunks each."""
        rng = np.random.default_rng(seed=1234)
        batch = rng.integers(0, 256, size=(2, 3072), dtype=np.uint8)
        result = np.array(blake3_hash(jnp.array(batch)))

        row0 = result[0].tobytes()
        row1 = result[1].tobytes()
        exp0 = reference_blake3(bytes(batch[0]))
        exp1 = reference_blake3(bytes(batch[1]))

        # Row 0 is computed correctly even on the buggy code...
        assert row0 == exp0, "row 0 unexpectedly wrong"
        # ...but row 1 reads uninitialized / clobbered scratch slots.
        assert row1 == exp1, (
            f"row 1 wrong: got {row1.hex()}, expected {exp1.hex()}"
        )


# ---------------------------------------------------------------------------
# Bug #2 / #3 — gridDim.y limit (65535) and missing launch error check
# ---------------------------------------------------------------------------

class TestBug2GridYLimit:
    """num_inputs above 65535 overflows gridDim.y on the chunk-hash kernel.

    blake3_hash_launch always launches with grid.y = num_inputs, so even
    single-chunk inputs hit this. CUDA caps gridDim.y at 65535; the launch fails
    with cudaErrorInvalidConfiguration. Because no kernel checks
    cudaGetLastError (#3), this surfaces either as a late XlaRuntimeError on
    synchronization or as silently wrong/garbage output.

    NOTE: may raise XlaRuntimeError rather than fail an assertion. Invalid
    configuration is a non-sticky error, so it should not poison later tests,
    but this is placed in its own class to keep it isolated.
    """

    def test_batch_over_65535(self):
        num_inputs = 70000  # > 65535
        rng = np.random.default_rng(seed=7)
        batch = rng.integers(0, 256, size=(num_inputs, 64), dtype=np.uint8)

        result = np.array(blake3_hash(jnp.array(batch)))
        jnp.square(jnp.array(batch)).sum().block_until_ready()

        # Spot-check a few rows across the batch.
        for i in [0, 65535, 65536, num_inputs - 1]:
            expected = reference_blake3(bytes(batch[i]))
            assert result[i].tobytes() == expected, (
                f"row {i} wrong/garbage (num_inputs={num_inputs} exceeds "
                f"gridDim.y limit of 65535)"
            )


# ---------------------------------------------------------------------------
# Bug #4 — int truncation of grid dimensions (documented, not runnable)
# ---------------------------------------------------------------------------

@pytest.mark.skip(reason="Bug #4 needs >2TB input or >2^31 rows to trigger the "
                         "(int) cast overflow in grid math — not allocatable.")
def test_bug4_int_truncation():
    pass


# ---------------------------------------------------------------------------
# Bug #5 — empty input hashes to the IV instead of the empty-string hash
# ---------------------------------------------------------------------------

class TestBug5EmptyInput:
    def test_zero_length_input(self):
        """A [1, 0] input should hash to BLAKE3("") but returns IV bytes."""
        data = jnp.zeros((1, 0), dtype=jnp.uint8)
        result = np.array(blake3_hash(data))
        expected = reference_blake3(b"")
        assert result[0].tobytes() == expected, (
            f"empty input: got {result[0].tobytes().hex()}, "
            f"expected {expected.hex()} (BLAKE3 of empty string)"
        )
