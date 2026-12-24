"""The run's accelerator as ``spectramr_io`` is handed it.

``run.device`` is resolved once, by ``core.compute_device``; the extension then serves that device
type (``spectramr_io.dispatch`` reads it off the call's tensors). This module owns which types the
extension serves and the check that a requested accelerator is one this build can serve: a CUDA
run on a wheel built without the ``cuda`` feature raises at resolution, never at the first op.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from spectramr.core.device_backend.cpu import CpuBackend
from spectramr.core.device_backend.cuda import CudaBackend

__all__ = [
    "IO_DEVICE_TYPES",
    "accelerator_provenance",
    "cuda_feature_built",
    "io_device",
    "keep_compiled_kernels",
    "require_io_serves",
]

#: Device types the extension serves; any other type has no io backend and raises.
IO_DEVICE_TYPES = (CpuBackend.device_type, CudaBackend.device_type)
_USER = "the run's accelerator"


def io_device(device: torch.device | str) -> torch.device:
    """``device`` as a ``torch.device`` the extension serves; any other type raises."""
    dev = torch.device(device)
    if dev.type not in IO_DEVICE_TYPES:
        raise NotImplementedError(
            f"spectramr_io has no {dev.type!r} backend (it serves {list(IO_DEVICE_TYPES)}) and "
            "never copies a tensor to the host behind the caller's back"
        )
    return dev


def cuda_feature_built() -> bool:
    """Whether the installed extension was built with the ``cuda`` feature (not whether a GPU exists)."""
    from spectramr.core import native_extension

    return bool(native_extension.extension_submodule(_USER, "gpu", ("available",)).available())


def require_io_serves(device: torch.device | str) -> torch.device:
    """``device`` itself, after checking the extension can serve it; a CUDA device needs the feature.

    Only the CUDA feature is checked here: a type with no io backend raises where an io op is
    called (:func:`io_device`), so a run that never reaches io is not refused.
    """
    dev = torch.device(device)
    if dev.type == CudaBackend.device_type and not cuda_feature_built():
        raise RuntimeError(
            f"device={str(device)!r} was resolved, but this spectramr_io was built without the "
            "cuda feature; install the cuda wheel (`maturin build --features cuda`). Nothing "
            "falls back to the host."
        )
    return dev


def keep_compiled_kernels(device: torch.device | str, cache_root: Path) -> None:
    """Keep the extension's compiled CUDA kernels under ``cache_root``; nothing on another device.

    Every process otherwise compiles each kernel module at its first use. Call it before the first
    device op: a module already loaded is not written. ``io_backend.gpu_provenance.kernel_cache``
    names the directory in the run's provenance.
    """
    if torch.device(device).type != CudaBackend.device_type:
        return
    from spectramr.core import native_extension

    gpu = native_extension.extension_submodule(_USER, "gpu", ("set_kernel_cache",))
    gpu.set_kernel_cache(cache_root.absolute() / "spectramr_io_kernels")


def accelerator_provenance(device: torch.device | str | None) -> dict[str, Any]:
    """The ``io_backend.accelerator`` stamp: the run device and the io backend it selects."""
    if device is None:
        return {"state": "absent", "reason": "no run device given"}
    dev = torch.device(device)
    served = dev.type in IO_DEVICE_TYPES
    try:
        cuda = cuda_feature_built()
    except ImportError as exc:
        cuda = f"unknown: {exc}"
    return {
        "requested": str(device),
        "device_type": dev.type,
        "io_backend": dev.type if served else None,
        "served": served and (dev.type != CudaBackend.device_type or cuda is True),
        "cuda_feature": cuda,
    }
