"""Register the device service as ``bootstrap.build_container`` does, for director tests.

``TrainingEnvironmentDirector`` takes its device from the container only; a test that
builds one without bootstrapping registers a CPU device here and removes it after.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from spectramr.domain.interfaces.service_interfaces import IDeviceManager
from spectramr.infrastructure.di.di_container import init_container
from spectramr.infrastructure.services.device_manager import DeviceManager


@contextmanager
def container_device(device: str = "cpu") -> Iterator[None]:
    container = init_container()
    added = not container.has_service(IDeviceManager)
    if added:
        container.register(IDeviceManager, DeviceManager(preferred_device=device))
    try:
        yield
    finally:
        if added:
            with container._lock:
                container._registrations.pop(IDeviceManager, None)
                container._singletons.pop(IDeviceManager, None)
