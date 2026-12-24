"""Device management service implementation."""

from typing import Any

import torch

from spectramr.core.compute_device import resolve_torch_device
from spectramr.domain.interfaces.service_interfaces import IDeviceManager
from spectramr.infrastructure.services.device_policy import (
    DevicePolicy,
    DevicePolicyConfig,
    DevicePolicyType,
)


class DeviceManager(IDeviceManager):
    """Concrete implementation of device management."""

    def __init__(self, preferred_device: str | None = None, *, pipeline: str = "train"):
        """Resolve the device once, through the accelerated-run contract.

        ``None`` and ``"auto"`` let the contract pick (it raises on a host without an
        accelerator unless CPU was opted into); ``"cpu"``, ``"cuda"``, ``"cuda:N"`` and ``"mps"``
        are requests it honours or refuses. There is no fallback to CPU here. ``pipeline`` names the
        run for the contract's messages: a run that already resolved its device passes its own.
        """
        self._device = torch.device(
            resolve_torch_device(
                preferred_device, pipeline=pipeline, source="DeviceManager(preferred_device=)"
            ).device
        )
        self._device_policy = DevicePolicy(
            DevicePolicyConfig(
                policy_type=DevicePolicyType.SPECIFIC,
                specific_device=str(self._device),
            ),
        )

    def get_device(self) -> torch.device:
        """Get the current device."""
        return self._device

    def move_to_device(self, data: Any) -> Any:
        """Move data to the current device."""
        return self._device_policy.move_to_device(data)

    def is_cuda_available(self) -> bool:
        """Check if CUDA is available."""
        return torch.cuda.is_available()
