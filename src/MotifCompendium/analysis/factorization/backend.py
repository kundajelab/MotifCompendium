"""Array backend for the solver: NumPy on the CPU, CuPy on a GPU.

The batched solver (:mod:`MotifCompendium.analysis.factorization.batched`) is written against an array module
``xp`` that is either :mod:`numpy` or :mod:`cupy`.  CuPy is imported only when
a GPU device is requested, so everything runs without it.

Devices are ``"cpu"``, ``"cuda"`` (the current GPU) or ``"cuda:K"``.  Dtypes are
``float64`` (the default; matches the CPU results) or ``float32``.  In float32,
the convergence tolerances are raised to what float32 can resolve (see
:func:`effective_tolerances`), and objective sums accumulate in float64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "DTYPES",
    "Backend",
    "get_backend",
    "array_module",
    "effective_tolerances",
]

DTYPES = ("float64", "float32")

#: tolerances below these are not resolvable in float32 and are raised to them
_FLOAT32_FLOOR = {"tol": 1e-6, "inner_tol": 1e-7, "nnls_tol": 1e-7}


def array_module(a: Any):
    """:mod:`numpy` or :mod:`cupy`, whichever ``a`` belongs to."""
    if type(a).__module__.startswith("cupy"):
        import cupy

        return cupy
    return np


@dataclass(frozen=True)
class Backend:
    """Where the solver runs: array module, device and working dtype."""

    xp: Any
    device: str
    dtype: Any
    device_id: int | None = None

    @property
    def is_gpu(self) -> bool:
        return self.device != "cpu"

    def asarray(self, a: Any, dtype: Any = None) -> Any:
        if self.is_gpu:
            with self.xp.cuda.Device(self.device_id):
                return self.xp.asarray(a, dtype=dtype or self.dtype)
        return np.asarray(a, dtype=dtype or self.dtype)

    def to_host(self, a: Any) -> np.ndarray:
        if self.is_gpu and type(a).__module__.startswith("cupy"):
            return a.get()
        return np.asarray(a)

    def free_bytes(self) -> int | None:
        """Free device memory, or None on the CPU (no limit is imposed there)."""
        if not self.is_gpu:
            return None
        with self.xp.cuda.Device(self.device_id):
            self.xp.get_default_memory_pool().free_all_blocks()
            free, _ = self.xp.cuda.runtime.memGetInfo()
        return int(free)

    def context(self):
        """Context manager that makes this backend's GPU current (no-op on CPU)."""
        if self.is_gpu:
            return self.xp.cuda.Device(self.device_id)
        import contextlib

        return contextlib.nullcontext()

    def describe(self) -> str:
        if not self.is_gpu:
            return f"cpu ({np.dtype(self.dtype).name})"
        with self.xp.cuda.Device(self.device_id):
            name = self.xp.cuda.runtime.getDeviceProperties(self.device_id)["name"]
        name = name.decode() if isinstance(name, bytes) else str(name)
        return f"{self.device} {name} ({np.dtype(self.dtype).name})"


def _disable_cub(cupy) -> None:
    """Use CuPy's own reduction kernels instead of CUB.

    With CuPy 14 and CUDA 12.6's NVRTC, CUB reductions fail to JIT-compile
    (bfloat16/half conversions in the bundled CCCL headers) for some array
    shapes -- even ``bool_array.any()`` -- and CuPy picks CUB by shape, so the
    failure appears only at some batch sizes.
    """
    try:
        from cupy._core import _accelerator
    except ImportError:  # pragma: no cover - other CuPy layouts
        return
    _accelerator.set_reduction_accelerators([])
    _accelerator.set_routine_accelerators([])


def get_backend(device: str = "cpu", dtype: str = "float64") -> Backend:
    """Resolve ``device`` / ``dtype`` strings to a :class:`Backend`."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    device = str(device).strip().lower()
    if device == "cpu":
        return Backend(xp=np, device="cpu", dtype=np.dtype(dtype))
    if device == "cuda" or device.startswith("cuda:") or device == "gpu":
        try:
            import cupy
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "--device cuda needs CuPy (conda install -c conda-forge cupy "
                "'cuda-version=12.*'), or use the motifcompendium-gpu environment "
                "(environment_gpu.yml)"
            ) from exc
        _disable_cub(cupy)
        if device.startswith("cuda:"):
            device_id = int(device.split(":", 1)[1])
        else:
            device_id = int(cupy.cuda.Device().id)
        n = cupy.cuda.runtime.getDeviceCount()
        if not 0 <= device_id < n:
            raise ValueError(f"no GPU {device_id} (found {n})")
        return Backend(
            xp=cupy,
            device=f"cuda:{device_id}",
            dtype=np.dtype(dtype),
            device_id=device_id,
        )
    raise ValueError(f"device must be 'cpu', 'cuda' or 'cuda:K', got {device!r}")


def effective_tolerances(dtype: Any, **tols: float) -> dict[str, float]:
    """Raise tolerances that ``dtype`` cannot resolve (only float32 is affected)."""
    if np.dtype(dtype) != np.float32:
        return dict(tols)
    return {k: max(float(v), _FLOAT32_FLOOR.get(k, 0.0)) for k, v in tols.items()}
