"""Validation-twin helpers of the diffusion strategy."""

from typing import Any

import torch

from spectramr.infrastructure.training.held_out_pass import held_out_active
from spectramr.infrastructure.training.strategies.input_noise_gain_seam import gain_declared_in


def _cold_twin_blocker(cls: Any, config: Any) -> str | None:
    """Why the cold cascade cannot score the validation twin for ``config``, else None."""
    from spectramr.infrastructure.training.utils.domain_inference import loader_serves_kspace

    family = cls.resolve_inference_family(config)
    served = "k-space" if loader_serves_kspace(config) else "image"
    if family != "cold_diffusion" or served != "k-space":
        return (
            "the validation twin corrupts the k-space measurement before the rung mask, which "
            f"only cold diffusion on k-space input reads; this arm is {family} on a loader "
            f"serving {served}"
        )
    if gain_declared_in(config):
        return (
            "ring_input_noise_gain_* is declared, and its second repetition (heldout_a) is "
            "not corrupted by the twin, so the gain would compare a corrupted input with a "
            "clean one"
        )
    return None


def _pin_twin_rung(
    pins: dict[float, tuple[torch.Tensor, torch.Tensor | None]],
    accel: float,
    mask: torch.Tensor,
    measured: torch.Tensor | None,
) -> None:
    """Record batch 0's rung in distribution; at a twin level, refuse a rung that moved.

    The twin corrupts acquired samples only, so the acquired lines, and the rung mask built
    from them, must be the ones the in-distribution call scored. One host sync per rung.
    """
    if not held_out_active():
        pins[accel] = (mask, measured)
        return
    pinned = pins.get(accel)
    if pinned is None:
        return
    lines_moved = measured is not None and pinned[1] is not None
    if not torch.equal(pinned[0], mask) or (lines_moved and not torch.equal(pinned[1], measured)):
        raise RuntimeError(
            f"validation twin: rung R={accel:g} moved on batch 0: the corrupted input's "
            "acquired lines or rung mask differ from the in-distribution call's, so the twin "
            "level would score a different acquisition"
        )
