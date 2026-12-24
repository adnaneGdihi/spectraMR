"""The device-backend layer: one class per device type behind one interface."""

from spectramr.core.device_backend.base import DeviceBackend
from spectramr.core.device_backend.oom import oom_exceptions
from spectramr.core.device_backend.registry import (
    accelerator_backends,
    backend_for,
    current_accelerator_backend,
    memory_backend,
)

__all__ = [
    "DeviceBackend",
    "accelerator_backends",
    "backend_for",
    "current_accelerator_backend",
    "memory_backend",
    "oom_exceptions",
]
