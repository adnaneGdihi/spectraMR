"""The bound ``reverse_decay``'s fitted envelope puts on the unmeasured coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from spectramr.data.normalization.kspace_log import compress_magnitude_log
from spectramr.models.diffusion.reverse_envelope import (
    _physical,
    divide_physical_magnitude,
    floored_magnitude,
    per_coefficient_support,
)

if TYPE_CHECKING:
    from torch import Tensor

    from spectramr.models.diffusion.reverse_decay import DecayEnvelope
    from spectramr.models.diffusion.reverse_decay_axis import DecayAxis


def unmeasured_decay_bins(
    obs: Tensor, x: Tensor, axis: DecayAxis, acquirable: Tensor | None = None
) -> Tensor:
    """``[B, 1, H, W]`` bool: coefficients no channel measured, in bins at distance ``>= 1``.

    ``acquirable`` drops the never-acquired lines: they are zero, so counting them in a
    bin's RMS would loosen its bound.
    """
    measured = (per_coefficient_support(obs, x) > 0).any(dim=-3, keepdim=True)
    target = ~measured & (axis.coord_map() >= 1)
    return target if acquirable is None else target & (acquirable > 0)


def decay_ceiling(envelope: DecayEnvelope, ratio: float, *, log_scaled: bool) -> Tensor:
    """Magnitude cap ``rho * kappa * E``, broadcastable to ``[B, 1, H, W]``, in the sampler's domain."""
    cap = ratio * envelope.crest.view(-1, 1, 1, 1) * envelope.rms_map
    return compress_magnitude_log(cap) if log_scaled else cap


def tighten_ceiling(
    ceil: Tensor, envelope: DecayEnvelope, obs: Tensor, x: Tensor, *, ratio: float, log_scaled: bool
) -> Tensor:
    """``ceil`` lowered to the decay cap on unmeasured coefficients at distance ``>= 1`` only.

    Measured coefficients keep ``ceil`` exactly, so a loop's existing clamp never
    moves an acquired line further through this change.
    """
    cap = decay_ceiling(envelope, ratio, log_scaled=log_scaled)
    target = unmeasured_decay_bins(obs, x, envelope.axis)
    ceil = ceil.expand(x.shape[0], 1, *x.shape[-2:])
    return torch.where(target, torch.minimum(ceil, cap), ceil)


def bound_bins_by_decay(
    x0: Tensor,
    envelope: DecayEnvelope,
    obs: Tensor,
    *,
    ratio: float,
    log_scaled: bool,
    eps: float = 1e-8,
    acquirable: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Divide the unmeasured coefficients by ``max(1, RMS / (rho E))``.

    The RMS is over the bin, or with a side balance over the readout window. Returns the
    estimate and the divisors, broadcastable to ``[B, 1, H, W]``.
    """
    axis = envelope.axis
    target = unmeasured_decay_bins(obs, x0, axis, acquirable)
    phys = _physical(floored_magnitude(x0, eps), log_scaled)
    if envelope.balance is None:
        divisor = axis.spread(_bin_divisor(phys, target, envelope, ratio, eps))
    else:
        energy = (phys * phys).mean(dim=-3, keepdim=True)
        divisor = envelope.balance.divisor(energy, target, envelope.rms_map, ratio=ratio, eps=eps)
    return divide_physical_magnitude(x0, divisor, target, log_scaled=log_scaled, eps=eps), divisor


def _bin_divisor(
    phys: Tensor, target: Tensor, envelope: DecayEnvelope, ratio: float, eps: float
) -> Tensor:
    axis = envelope.axis
    weight = target.expand_as(phys).to(phys.dtype)
    count = axis.reduce_sum(weight)
    # Floored so a bin with no unmeasured coefficient has a finite gradient (its divisor is 1).
    rms = torch.sqrt(
        (axis.reduce_sum(phys * phys * weight) / count.clamp_min(1.0)).clamp_min(eps * eps)
    )
    divisor = (rms / (ratio * envelope.bin_rms())).clamp_min(1.0)
    return torch.where(count > 0, divisor, torch.ones_like(divisor))


__all__ = [
    "bound_bins_by_decay",
    "decay_ceiling",
    "tighten_ceiling",
    "unmeasured_decay_bins",
]
