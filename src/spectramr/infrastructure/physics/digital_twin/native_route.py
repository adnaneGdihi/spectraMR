"""The twin's degradation-only forward on spectramr_io, when the native twin serves the call.

``DigitalTwinSimulator.forward`` asks :func:`native_forward` first. A call it does not serve
returns ``None`` and runs on torch; the reason is stamped into the degradation ledger, so the
run's provenance says which route ran. Served: a ``(B, C, H, W)`` complex64 CPU or CUDA batch, no marker
embedding, coil maps, external field or fixed SNR, and no stage whose torch run leaves a
``last_*`` field behind (the native twin returns no side outputs yet). Registry axes are not
part of the native plan: the caller applies them to the returned batch.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.degrade_seam import (
    DEVICE_TYPES,
    degrade_twin,
    stamp_twin_route,
)
from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS

#: Stages whose torch run publishes ``last_b0_field`` / ``last_pe_shift_field`` / the mask.
_SIDE_OUTPUT_STAGES = frozenset({"b0_distortion", "undersampling"})


def _refusal(twin: Any, x: torch.Tensor, extras: dict[str, bool]) -> str | None:
    for name, given in extras.items():
        if given:
            return f"{name} is not served by the native twin"
    if x.device.type not in DEVICE_TYPES:
        return f"{x.device.type} input: the native twin runs on cpu and cuda"
    if x.dim() != 4 or x.dtype != torch.complex64:
        return f"input {tuple(x.shape)} {x.dtype}: the native twin runs (B, C, H, W) complex64"
    if x.requires_grad:
        return "input requires grad: the native twin has no backward"
    if tuple(x.shape[-2:]) != tuple(twin.im_size):
        return f"input {tuple(x.shape[-2:])} is not the twin's im_size {tuple(twin.im_size)}"
    return None


def native_forward(
    twin: Any,
    x: torch.Tensor,
    *,
    snr_target: float | None,
    coil_sensitivities: torch.Tensor | None,
    cf: float,
    degradation_only: bool,
    external_b0_field: torch.Tensor | None,
    seed: int,
    geometry: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """``twin.forward``'s 3-tuple from the native twin, or ``None`` (stamped) when not served."""
    reason = _refusal(
        twin,
        x,
        {
            "markers (degradation_only=False)": not degradation_only,
            "snr_target": snr_target is not None,
            "coil_sensitivities": coil_sensitivities is not None,
            "external_b0_field": external_b0_field is not None,
            "a per-call geometry": geometry is not None,
        },
    )
    if reason is None:
        side = sorted(s for s in _SIDE_OUTPUT_STAGES if getattr(twin, _NATIVE_STAGE_FLAGS[s]))
        if side:
            reason = f"stage(s) {side} publish last_* side outputs the native twin does not return"
    plan = None
    if reason is None:
        # Function-local: the plan's package imports the twin provider, which imports this module.
        from spectramr.data.plane.project.digital_twin_plan import twin_plan

        try:
            plan = twin_plan(twin, degradation_only=True, cf=cf, registry_tail=True)
        except ValueError as exc:  # an option the plan names and refuses
            reason = str(exc)
    if plan is None:
        stamp_twin_route(reason or "no plan")
        return None
    corrupted = degrade_twin(x, *plan, seed)
    return corrupted, torch.zeros_like(x[:, :1]), x
