"""Everything of the solver that depends on the device: the array module, host copies, FFTs, the clock, the exchange with JAX. The rest of the package
uses the array module's common functions only, so another vendor's library with numpy's interface is put in here."""
import os
import time

import numpy as np

WORKERS = int(os.environ.get("OMP_NUM_THREADS", 1))                 # threads of a host FFT


def array_module(gpu):
    if not gpu:
        return np
    import cupy
    return cupy


def host(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def fft(xp, name, x, shape):
    """fftn, ifftn, rfftn or irfftn over the last three axes of x (..., grid), all leading axes in one batch; shape: the real grid (irfftn)."""
    more = dict(s=shape) if name == "irfftn" else {}
    if xp is np:
        import scipy.fft
        return getattr(scipy.fft, name)(x, axes=(-3, -2, -1), workers=WORKERS, **more)
    return getattr(xp.fft, name)(x, axes=(-3, -2, -1), **more)


def now(xp):
    """The time with the device's work finished."""
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
    return time.perf_counter()


def memory_gb(xp):
    return None if xp is np else xp.get_default_memory_pool().total_bytes() / 1e9


def to_jax(xp, x):
    if xp is np:
        return x
    import jax.numpy as jnp
    return jnp.from_dlpack(xp.ascontiguousarray(x))


def from_jax(xp, x):
    return np.asarray(x) if xp is np else xp.from_dlpack(x)
