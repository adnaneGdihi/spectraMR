"""Core utilities package.

This package contains generic utilities that can be used across different
parts of the spectraMR system. These utilities are not specific to any particular
model or domain.
"""

import importlib
from typing import Any

# Lazy: device_utils imports torch, and path_normalizer (imported by the torch-free CLI
# config path) runs this package __init__ first.
_DEVICE_UTILS = frozenset(
    {
        "create_device_aligned_tensor",
        "ensure_device_consistency",
        "get_device",
        "get_device_dtype_info",
        "log_memory_usage",
        "safe_to_device",
        "validate_device_consistency",
    }
)

__all__ = sorted(_DEVICE_UTILS)


def __getattr__(name: str) -> Any:
    if name in _DEVICE_UTILS:
        value = getattr(importlib.import_module(".device_utils", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
