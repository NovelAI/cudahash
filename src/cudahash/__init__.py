import jax
import cudahash_lib.cudahash_ffi as cudahash_ffi

from .ops import blake3_hash
from ._version import version as __version__

def _register_custom_calls():
    for name, value in cudahash_ffi.get_ffi_registrations().items():
        jax.ffi.register_ffi_target(name, value, platform="CUDA")

_register_custom_calls()

__all__ = ["blake3_hash", "__version__"]
