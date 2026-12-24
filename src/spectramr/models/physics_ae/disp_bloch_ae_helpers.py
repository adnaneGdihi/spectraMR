"""Small helpers of the dispersion Bloch autoencoder: positivity, per-field times, channel view."""

from __future__ import annotations

import torch
import torch.nn as nn


def _softplus_positive(x: torch.Tensor, floor: float = 1e-6) -> torch.Tensor:
    """Map an unconstrained head to a strictly positive quantity."""
    return nn.functional.softplus(x) + floor


def _per_field_times(name: str, values: object, n_fields: int) -> tuple[float, ...]:
    """Validate a per-field TR or TE declaration: one positive time per field."""
    if values is None:
        raise ValueError(
            f"DL-BAE requires model_kwargs.{name}: one time (s) per entry of "
            "fields_present. The render depends on it, so there is no default (#1712)."
        )
    times = tuple(float(v) for v in values)  # type: ignore[attr-defined]
    if len(times) != n_fields or any(t <= 0.0 for t in times):
        raise ValueError(
            f"{name} must name one positive time (s) per field ({n_fields}); got {times!r}."
        )
    return times


def _as_channel(value: float | torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """A scalar or ``[M']`` time as a ``[1, M', 1, 1]`` tensor on ``like``'s device."""
    t = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return t.view(1, -1, 1, 1) if t.ndim == 1 else t
