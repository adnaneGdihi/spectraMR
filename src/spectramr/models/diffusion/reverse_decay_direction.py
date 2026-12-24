"""Which side of the readout is louder, for the ``_directional`` decay envelope.

``reverse_decay`` fits the energy of k-space against the distance from the centre, the same
on every side. Along the readout the two sides differ, by more than 10 dB on some low-field
T1 scans: the echo peak sits off the centre column. Every measured line shows both sides in
full, so the imbalance is read off the data. With ``P(r)`` the power at readout offset ``r``,
averaged over the measured lines and over ``WINDOW`` samples,

.. math::

    g^2(r) = \\frac{2 P(r)}{P(r) + P(-r)}, \\qquad E^2(k) = S^2(|k|)\\, g^2(r) + \\sigma^2.

``g^2(r) + g^2(-r) = 2``, so the fitted decay keeps its energy at each distance and only its
split between the sides moves: ``E`` stays high on the side the data rises toward. The full
readout SHAPE is not used: it narrows toward the centre, so at R = 32, where only central lines
are measured, it removed a fifth to a third of the true outer signal. ``P`` keeps its noise,
which draws ``g^2`` to 1 where there is no signal to compare.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from spectramr.models.diffusion.reverse_decay_axis import row_index

if TYPE_CHECKING:
    from torch import Tensor

#: Readout samples averaged together, in the profile and in the estimate it bounds.
WINDOW = 9


def _windowed(t: Tensor, dim: int) -> Tensor:
    """Sum of ``[B, 1, H, W]`` over ``WINDOW`` samples along ``dim``, zeros past the edges."""
    kernel, pad = ((WINDOW, 1), (WINDOW // 2, 0)) if dim == -2 else ((1, WINDOW), (0, WINDOW // 2))
    return F.avg_pool2d(t, kernel, stride=1, padding=pad, divisor_override=1)


@dataclass(frozen=True)
class SideBalance:
    """``g2``: ``[B, 1, 1, W]`` for row lines (``line_dim`` -2), ``[B, 1, H, 1]`` for columns (-1)."""

    g2: Tensor
    line_dim: int

    def split(self, signal: Tensor, sigma2: Tensor) -> Tensor:
        """Power ``S^2 g^2 + sigma^2`` per coefficient, of the signal power ``S^2`` and ``[B]`` noise."""
        # A positive floor: S^2 is infinite where nothing is bounded.
        return signal * self.g2.clamp_min(1e-12) + sigma2.view(-1, 1, 1, 1)

    def divisor(
        self, energy: Tensor, target: Tensor, envelope: Tensor, *, ratio: float, eps: float
    ) -> Tensor:
        """``max(1, RMS / (ratio E))`` per coefficient, both RMS over the window around it.

        ``energy`` is the coil-mean power of the estimate and ``target`` the bounded
        coefficients, both ``[B, 1, H, W]``; ``envelope`` is ``E``, infinite where unbounded.
        """
        across = _across(self.line_dim)
        allowed = torch.where(target, envelope, torch.zeros_like(energy)) ** 2
        # Floored for a finite gradient where the window holds no bounded coefficient.
        floor = eps * eps
        rms = _windowed(energy * target.to(energy.dtype), across).clamp_min(floor).sqrt()
        limit = ratio * _windowed(allowed, across).clamp_min(floor).sqrt()
        return torch.where(target, (rms / limit).clamp_min(1.0), torch.ones_like(rms))


def _across(line_dim: int) -> int:
    """The readout dimension: the one the lines run along."""
    return -1 if line_dim == -2 else -2


def side_balance(power: Tensor, support: Tensor, line_dim: int) -> SideBalance:
    """Read the balance off the measured lines, each one off the centre counting equally."""
    across = _across(line_dim)
    off_centre = (row_index(power.shape[line_dim], power.device) >= 1).unsqueeze(across)
    used = (support & off_centre).to(power.dtype)
    held = power * used
    level = held.sum(across, keepdim=True) / used.sum(across, keepdim=True).clamp_min(1.0)
    share = torch.where(level > 0, held / level, torch.zeros_like(held))
    total = _windowed(share.sum(line_dim, keepdim=True), across)
    seen = _windowed(used.sum(line_dim, keepdim=True), across)
    here = total / seen.clamp_min(1.0)
    size = power.shape[across]
    mirror = (2 * (size // 2) - torch.arange(size, device=power.device)) % size
    both = here + here.index_select(across, mirror)
    g2 = torch.where(both > 0, 2.0 * here / both, torch.ones_like(here))
    return SideBalance(g2, line_dim)


__all__ = ["WINDOW", "SideBalance", "side_balance"]
