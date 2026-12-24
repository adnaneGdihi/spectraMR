"""Bring a registry degradation's output back to the real/complex domain of its input."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.registry_queries import affected_components

__all__ = ["match_input_domain"]


def match_input_domain(axis: str, before: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out`` in the domain of ``before``: magnitude for a real input, phase kept for a complex one.

    Some registry operators are intrinsically real (rician acts on the magnitude). Casting
    real to complex would zero the phase, so the input's phase is re-attached instead; that
    is only sound for an axis whose ``affects`` excludes phase, otherwise this raises.
    """
    if before.is_complex() and not out.is_complex():
        if "phase" in affected_components(axis):
            raise ValueError(
                f"Degradation {axis!r} declares it affects phase but returned a real tensor, "
                "so its phase change cannot be recovered. Fix the registry entry or the op."
            )
        return torch.polar(out.to(before.real.dtype), torch.angle(before))
    if not before.is_complex() and out.is_complex():
        return out.abs().to(before.dtype)
    return out
