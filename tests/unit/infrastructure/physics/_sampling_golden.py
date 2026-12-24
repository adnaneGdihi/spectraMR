"""Shared builders for the sampling characterisation goldens (no pytest collection here)."""

from __future__ import annotations

import hashlib
from typing import Any

import torch

from spectramr.infrastructure.physics.sampling import (
    create_kspace_accelerator,
    family_max_acceleration,
)


def mask_record(mask: torch.Tensor) -> dict[str, Any]:
    """A binary mask, exactly: shape, popcount and a digest of its bits."""
    bits = (mask.detach().cpu() != 0).to(torch.uint8)
    return {
        "shape": list(mask.shape),
        "ones": int(bits.sum()),
        "sha": hashlib.sha256(bits.numpy().tobytes()).hexdigest()[:20],
    }


def outcome(fn: Any) -> Any:
    """The value ``fn`` returns, or the exception type and message it raises."""
    try:
        return fn()
    except Exception as exc:
        return {"raises": type(exc).__name__, "message": str(exc)[:120]}


def build(name: str, **kwargs: Any) -> Any:
    """The production factory, with the ladder every extra golden shares."""
    base = {"num_timesteps": 8, "max_acceleration": 16.0, "base_acceleration": 2.0, "seed": 3}
    merged = {**base, **kwargs}
    limit = family_max_acceleration(name)
    if limit is not None and "max_acceleration" not in kwargs:
        merged["max_acceleration"] = limit  # a family's own bound: the mask is the same block
    return create_kspace_accelerator(acceleration_type=name, **merged)
