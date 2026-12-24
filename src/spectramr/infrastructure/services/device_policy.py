"""Device Policy Helper for Centralized Device Management

This module provides a centralized device policy helper that standardizes
device assignment across the spectraMR project. It replaces scattered .to(device)
calls with a consistent, testable interface.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

import torch
from torch import nn

from spectramr.core.compute_device import resolve_torch_device
from spectramr.core.device_backend import current_accelerator_backend

logger = logging.getLogger(__name__)


class DevicePolicyType(Enum):
    """Device policy types for different use cases."""

    AUTO = "auto"  # Auto-select best available device
    CUDA = "cuda"  # Force CUDA if available
    CPU = "cpu"  # Force CPU
    SPECIFIC = "specific"  # Specific device (e.g., cuda:1)


@dataclass(frozen=True)
class DevicePolicyConfig:
    """Configuration for device policy.

    There is no CPU fallback: silently degrading a GPU run to CPU is the failure mode this
    project refuses (CLAUDE.md pitfall #9, and the accelerated-run contract in
    :mod:`spectramr.core.compute_device`). A caller that wants CPU asks for
    ``DevicePolicyType.CPU``.
    """

    policy_type: DevicePolicyType
    specific_device: str | None = None


class DevicePolicy:
    """Centralized device policy helper for consistent device management.

    This class provides a single point of control for device assignment,
    replacing scattered .to(device) calls throughout the codebase.

    ### Device Resolution Ladder
    ```mermaid
    graph TD
        A[Policy] --> B[type -> spec: cpu, cuda, auto or the specific device]
        B --> C[compute_device.resolve_torch_device]
        C -- device --> D[Return device]
        C -- unavailable --> G[Raise AcceleratorRequiredError]
    ```
    """

    def __init__(self, config: DevicePolicyConfig | None = None):
        """Initialize device policy.

        Args:
            config: Device policy configuration. If None, uses AUTO policy.

        """
        if config is None:
            config = DevicePolicyConfig(policy_type=DevicePolicyType.AUTO)

        self.config = config
        self._device_cache: dict[str, torch.device] = {}
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate the device policy configuration."""
        if self.config.policy_type == DevicePolicyType.SPECIFIC:
            if not self.config.specific_device:
                raise ValueError("specific_device must be provided for SPECIFIC policy")

    def get_device(self) -> torch.device:
        """Get the target device based on policy.

        Returns:
            torch.device: The target device

        """
        cache_key = f"{self.config.policy_type.value}_{self.config.specific_device}"

        if cache_key in self._device_cache:
            return self._device_cache[cache_key]

        device = self._resolve_device()
        self._device_cache[cache_key] = device
        return device

    def _resolve_device(self) -> torch.device:
        """Resolve the policy to a device through ``core.compute_device``, the one owner.

        The policy only chooses the request; availability, the accelerated-run contract and the
        ``cuda:N`` range check are the owner's.
        """
        kind = self.config.policy_type
        if kind == DevicePolicyType.SPECIFIC:
            spec = self.config.specific_device
            if spec is None:
                raise ValueError("specific_device must be provided for SPECIFIC policy")
        elif kind in (DevicePolicyType.CPU, DevicePolicyType.CUDA, DevicePolicyType.AUTO):
            spec = kind.value
        else:
            raise ValueError(f"Unknown policy type: {kind}")
        # AUTO is the one request that leaves the choice to the contract (heavy: raises without an
        # accelerator); the others name a device, so a missing one raises whatever the pipeline.
        pipeline = "train" if kind == DevicePolicyType.AUTO else "device_policy"
        return torch.device(
            resolve_torch_device(spec, pipeline=pipeline, source=f"DevicePolicy({spec})").device
        )

    def move_to_device(
        self,
        data: Any,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> Any:
        """Move data to the target device.

        Args:
            data: Data to move (tensor, model, list, dict, etc.)
            dtype: Optional dtype conversion
            non_blocking: Whether to use non-blocking transfer

        Returns:
            Data moved to target device

        """
        device = self.get_device()
        return self._move_data_to_device(data, device, dtype, non_blocking)

    def _move_data_to_device(
        self,
        data: Any,
        device: torch.device,
        dtype: torch.dtype | None,
        non_blocking: bool,
    ) -> Any:
        """Internal method to move data to device."""
        if data is None:
            return data

        # Handle tensors
        if isinstance(data, torch.Tensor):
            if dtype is not None:
                return data.to(device=device, dtype=dtype, non_blocking=non_blocking)
            return data.to(device=device, non_blocking=non_blocking)

        # Handle models
        if isinstance(data, nn.Module):
            return self._move_model_to_device(data, device, dtype, non_blocking)

        # Handle collections
        if isinstance(data, (list, tuple)):
            moved_items = [
                self._move_data_to_device(item, device, dtype, non_blocking) for item in data
            ]
            return type(data)(moved_items)

        if isinstance(data, dict):
            return {
                key: self._move_data_to_device(value, device, dtype, non_blocking)
                for key, value in data.items()
            }

        # Return as-is if not movable
        return data

    def _move_model_to_device(
        self,
        model: nn.Module,
        device: torch.device,
        dtype: torch.dtype | None,
        non_blocking: bool,
    ) -> nn.Module:
        """Move model to device with proper parameter/buffer handling."""
        # Move model
        model = model.to(device=device, non_blocking=non_blocking)

        # Convert dtype if specified
        if dtype is not None:
            model = model.to(dtype=dtype)

        # Ensure all parameters are on target device
        for param in model.parameters():
            if param.device != device:
                param.data = param.data.to(device=device, non_blocking=non_blocking)

        # Ensure all buffers are on target device
        for buffer in model.buffers():
            if buffer.device != device:
                buffer.data = buffer.data.to(device=device, non_blocking=non_blocking)

        return model

    def clear_cache(self) -> None:
        """Clear device cache."""
        self._device_cache.clear()
        backend = current_accelerator_backend()
        if backend is not None:
            backend.empty_cache()


# Convenience functions for common use cases
def create_auto_device_policy() -> DevicePolicy:
    """Create a device policy that auto-selects the best available device."""
    return DevicePolicy(DevicePolicyConfig(policy_type=DevicePolicyType.AUTO))


def create_cpu_device_policy() -> DevicePolicy:
    """Create a device policy that forces CPU usage."""
    return DevicePolicy(DevicePolicyConfig(policy_type=DevicePolicyType.CPU))


def create_cuda_device_policy() -> DevicePolicy:
    """Create a device policy that requires CUDA."""
    return DevicePolicy(DevicePolicyConfig(policy_type=DevicePolicyType.CUDA))


def create_specific_device_policy(device: str) -> DevicePolicy:
    """Create a device policy for a specific device."""
    return DevicePolicy(
        DevicePolicyConfig(
            policy_type=DevicePolicyType.SPECIFIC,
            specific_device=device,
        ),
    )


# Global default policy instance
_default_device_policy: DevicePolicy | None = None


def get_default_device_policy() -> DevicePolicy:
    """Get the default device policy instance."""
    global _default_device_policy
    if _default_device_policy is None:
        _default_device_policy = create_auto_device_policy()
    return _default_device_policy


def set_default_device_policy(policy: DevicePolicy) -> None:
    """Set the default device policy instance."""
    global _default_device_policy
    _default_device_policy = policy


def move_to_device_auto(data: Any, **kwargs: Any) -> Any:
    """Move data to device using the default auto policy.

    Args:
        data: Data to move
        **kwargs: Additional arguments for move_to_device

    Returns:
        Data moved to device

    """
    return get_default_device_policy().move_to_device(data, **kwargs)
