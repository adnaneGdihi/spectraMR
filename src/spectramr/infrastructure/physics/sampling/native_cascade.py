"""The whole ``[T, 1, H, W]`` cascade of a native accelerator, nesting enforcement and provenance."""

from __future__ import annotations

import logging
from typing import Any

import torch

from .native_spec import masks, native_spec

logger = logging.getLogger(__name__)


def build_cascade(
    accelerator: Any,
    image_shape: tuple[int, int],
    device: torch.device,
    *,
    enforce_nested: bool,
    nested_tolerance: float,
) -> torch.Tensor:
    """Draw 0 of ``accelerator`` at every timestep, bool ``[T, 1, H, W]`` on ``device``.

    With ``enforce_nested`` the cascade is coerced to ``M_{t+1} <= M_t`` and raises when a rung
    keeps less than ``nested_tolerance`` of its own raw draw; a loss inside the tolerance warns.
    """
    spec = native_spec(accelerator)
    kwargs = {"seed": spec.seed, "shape": image_shape, "device": device, "dtype": torch.bool}
    raw = masks.cascade(spec.family, spec.params, spec.schedule, **kwargs)
    if not enforce_nested:
        return raw
    nested = masks.cascade(
        spec.family, spec.params, spec.schedule, nested_tolerance=nested_tolerance, **kwargs
    )
    _warn_nesting_loss(accelerator, spec.family, raw, nested, nested_tolerance)
    return nested


def _warn_nesting_loss(
    accelerator: Any, family: str, raw: torch.Tensor, nested: torch.Tensor, tolerance: float
) -> None:
    """Say what enforcement deleted, so an arm is not reported at a declared R it does not realise."""
    # One host read per table build, never per step.
    counts = torch.stack([raw.flatten(1).sum(1), nested.flatten(1).sum(1)]).cpu()
    area = float(raw[0].numel())
    for t in torch.nonzero(counts[1] < counts[0]).flatten().tolist():
        raw_fraction, kept_fraction = (float(c) / area for c in counts[:, t])
        logger.warning(
            "enforce_nested: nesting deleted %.4f of k-space at t=%d that %s's own draw had kept "
            "(%.4f enforced vs %.4f raw), so the masks realise R=%.2f where the schedule declares "
            "R=%.2f. This is within nested_tolerance=%g so it is allowed, but metrics and "
            "provenance record the DECLARED value. Lower max_acceleration, pick a family that "
            "nests exactly, or raise nested_tolerance deliberately.",
            raw_fraction - kept_fraction,
            t,
            family,
            kept_fraction,
            raw_fraction,
            1.0 / kept_fraction if kept_fraction > 0.0 else float("inf"),
            max(1.0, accelerator.get_acceleration_factor(t)),
            tolerance,
        )


def mask_backend_provenance(family: str, device: torch.device) -> dict[str, Any]:
    """Which implementation draws the masks of registered family ``family`` on ``device``."""
    from spectramr.core.native_extension import extension_version

    from .registry import _ACCELERATOR_REGISTRY, _resolve_accelerator_cls

    cls = _resolve_accelerator_cls(_ACCELERATOR_REGISTRY[family], family)
    native = getattr(cls, "native_family", None)
    if native is None:
        return {"mask_backend": "torch", "family": family}
    return {
        "mask_backend": "spectramr_io.masks",
        "family": native,
        "device_backend": masks.backend(device, op="timestep"),
        "version": extension_version(),
    }
