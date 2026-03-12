from functools import partial

import jax
import jax.numpy as jnp
from jax import core, dtypes
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import mlir, xla, batching

# ==== Register primitive ====

_blake3_hash_p = Primitive("blake3_hash")
_blake3_hash_p.multiple_results = False
_blake3_hash_p.def_impl(partial(xla.apply_primitive, _blake3_hash_p))

# ==== Frontend ====

def blake3_hash(data: jax.Array) -> jax.Array:
    """Compute BLAKE3 hash of each row in data.

    Args:
        data: uint8 array of shape [num_inputs, input_len]

    Returns:
        uint8 array of shape [num_inputs, 32] — 32-byte BLAKE3 hash per input
    """
    if data.ndim == 1:
        data = data[None, :]
        return _blake3_hash_p.bind(data)[0]
    assert data.ndim == 2, f"blake3_hash: data must be 1D or 2D, got {data.ndim}D"
    assert data.dtype == jnp.uint8, f"blake3_hash: data must be uint8, got {data.dtype}"
    return _blake3_hash_p.bind(data)

# ==== Abstract evaluation ====

def _blake3_hash_abstract(data):
    assert data.dtype == jnp.uint8
    assert len(data.shape) == 2
    num_inputs = data.shape[0]
    return ShapedArray([num_inputs, 32], jnp.uint8)

_blake3_hash_p.def_abstract_eval(_blake3_hash_abstract)

# ==== HLO lowering ====

def _blake3_hash_lowering(data):
    num_inputs = data.shape[0]
    input_len = data.shape[1]
    num_chunks = max(1, (input_len + 1023) // 1024)

    out_shape = (num_inputs, 32)
    temp_shape = (num_inputs, num_chunks, 8)

    out_types = [
        jax.ShapeDtypeStruct(out_shape, jnp.uint8),
        jax.ShapeDtypeStruct(temp_shape, jnp.uint32),
        jax.ShapeDtypeStruct(temp_shape, jnp.uint32),
    ]

    # ffi_call returns (output, temp_a, temp_b) — we only want output
    result = jax.ffi.ffi_call(
        "blake3_hash",
        result_shape_dtypes=out_types,
        has_side_effect=False,
        input_layouts=[None],
        output_layouts=[None, None, None],
    )(data)

    return result[0]

def _blake3_hash_lowering_mlir(ctx, data):
    return mlir.lower_fun(
        _blake3_hash_lowering, multiple_results=False
    )(ctx, data)

mlir.register_lowering(
    _blake3_hash_p,
    _blake3_hash_lowering_mlir,
    platform="gpu",
)

# ==== VMap rules ====

def _blake3_hash_batch(vector_arg_values, batch_axes):
    (data,) = vector_arg_values
    (batch_axis,) = batch_axes
    assert isinstance(batch_axis, int)

    # Move batch axis to front
    data = jnp.moveaxis(data, batch_axis, 0)
    # data is now [batch, num_inputs, input_len] — merge batch into num_inputs
    batch_size, num_inputs, input_len = data.shape
    data = data.reshape(batch_size * num_inputs, input_len)
    result = blake3_hash(data)
    result = result.reshape(batch_size, num_inputs, 32)
    return result, 0

batching.primitive_batchers[_blake3_hash_p] = _blake3_hash_batch
