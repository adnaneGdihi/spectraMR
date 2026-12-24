"""Which :class:`DeviceBackend` serves a device.

Stateless lookup: ``backend_for(tensor.device)``. There is no stored process-wide backend, because
the policy (``compute_device``) is legitimately called with different devices in one process
(campaigns, tests); ``current_accelerator_backend()`` derives "the one this process would use".
An unknown device type raises, it never maps to CPU.
"""

from __future__ import annotations

import torch

from spectramr.core.device_backend.base import DeviceBackend
from spectramr.core.device_backend.cpu import CpuBackend
from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.core.device_backend.mps import MpsBackend

_BACKENDS: dict[str, DeviceBackend] = {
    backend.device_type: backend for backend in (CudaBackend(), CpuBackend(), MpsBackend())
}


def backend_for(device: torch.device | str) -> DeviceBackend:
    """The backend for ``device``'s type; a type with no backend raises."""
    device_type = torch.device(device).type
    try:
        return _BACKENDS[device_type]
    except KeyError:
        raise ValueError(
            f"no device backend for device type {device_type!r}; known: {sorted(_BACKENDS)}"
        ) from None


def accelerator_backends() -> list[DeviceBackend]:
    """Every accelerator backend this process can use, CPU excluded."""
    return [b for b in _BACKENDS.values() if b.is_accelerator and b.is_available()]


def memory_backend(device: torch.device | str | None = None) -> DeviceBackend | None:
    """The backend that can report memory for ``device``, else ``None``.

    ``None`` means "the accelerator this process would use". A backend qualifies only when it has
    device memory counters and is available, so a caller guards once with ``is not None`` instead of
    spelling ``reports_memory`` and ``is_available`` at every site.
    """
    backend = current_accelerator_backend() if device is None else backend_for(device)
    if backend is None or not backend.reports_memory or not backend.is_available():
        return None
    return backend


def current_accelerator_backend() -> DeviceBackend | None:
    """The accelerator backend this process would use, or ``None`` on a host without one.

    Derived on each call, in the order the backends are registered (CUDA, then MPS), so it holds no
    state. For a site with no device in hand; a site that has a device or tensor asks
    ``backend_for(device)`` instead.
    """
    return next(iter(accelerator_backends()), None)
