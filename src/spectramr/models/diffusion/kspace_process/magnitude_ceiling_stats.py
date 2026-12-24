"""Binding statistics of the magnitude ceiling (how much of a plane the clamp binds)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from spectramr.models.diffusion.kspace_process.paired import paired_squared_magnitude

if TYPE_CHECKING:
    from torch import Tensor


def ceiling_bind_mask(
    x: Tensor, ceiling: Tensor, eps: float = 1e-8
) -> tuple[Tensor, Tensor, Tensor]:
    """``(binds, bounded, |x| / ceiling)`` per coefficient, ``[..., C // 2, H, W]``, without a gradient."""
    with torch.no_grad():
        modulus = torch.sqrt(paired_squared_magnitude(x).clamp_min(eps * eps))
        bounded = (~torch.isposinf(ceiling)).expand_as(modulus)
        safe_ceiling = torch.where(bounded, ceiling.expand_as(modulus), torch.ones_like(modulus))
        ratio = modulus / safe_ceiling.clamp_min(eps)
    return bounded & (ratio > 1.0), bounded, ratio


def ceiling_binding_stats(x: Tensor, ceiling: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """``(fraction, mean overshoot)`` of the bounded coefficients ``clamp_to_magnitude_ceiling`` binds.

    Above the ceiling the clamp passes no magnitude gradient, so a post-DC loss
    cannot pull an overshoot down there; the fraction says how much of the plane
    is in that dead zone. ``+inf`` entries are unbounded and excluded. The
    overshoot is the mean of ``|x| / ceiling`` over the bound coefficients, 1.0
    when none bind. Both are 0-dim device tensors, computed without a gradient
    or a host sync, so they can ride the training metrics.
    """
    return binding_stats_from_mask(*ceiling_bind_mask(x, ceiling, eps))


def binding_stats_from_mask(binds: Tensor, bounded: Tensor, ratio: Tensor) -> tuple[Tensor, Tensor]:
    """:func:`ceiling_binding_stats` from a mask already built by :func:`ceiling_bind_mask`."""
    with torch.no_grad():
        n_bounded = bounded.sum().clamp_min(1)
        n_binds = binds.sum()
        fraction = n_binds / n_bounded
        overshoot = torch.where(
            n_binds > 0, (ratio * binds).sum() / n_binds.clamp_min(1), torch.ones_like(fraction)
        )
    return fraction.float(), overshoot.float()
