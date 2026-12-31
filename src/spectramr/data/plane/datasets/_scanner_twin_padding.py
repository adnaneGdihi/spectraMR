"""The coil channels of an item whose scanner has fewer coils than the run's ``n_coils``: zeros after
its own. All data is SIMULATED.

A coil with a zero map and zero k-space drops out of data consistency (``A x`` and ``A^H y`` are
sums over coils), the coil combinations and the maps' root sum of squares, and carries no noise.
The padding is the last thing done to an item, after its intensity scale and targets."""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["COIL_KEYS", "padded_coils"]

#: The keys whose dim -3 is the coils when they are complex; a real ``input`` is a combined image.
COIL_KEYS = ("input", "target", "measured_kspace", "sensitivity_complex", "contrast_kspace")


def padded_coils(config: Any, preset: str, item: dict[str, Any]) -> dict[str, Any]:
    """``item`` with ``config.n_coils`` coil channels; the same object when ``preset`` names no
    count of its own."""
    own = config.scanners[preset].n_coils
    if own is None:
        return item
    out = dict(item)
    for key in COIL_KEYS:
        value = out.get(key)
        if isinstance(value, torch.Tensor) and value.is_complex() and value.shape[-3] == own:
            pad = value.new_zeros((*value.shape[:-3], config.n_coils - own, *value.shape[-2:]))
            out[key] = torch.cat([value, pad], dim=-3)
    out["metadata"] = {**out.get("metadata", {}), "n_coils": own}
    return out
