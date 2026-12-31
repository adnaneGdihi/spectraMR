"""Teichmüller-geodesic schedule head for k-space cold diffusion (§6).

Tiny MLP ``r_ψ : [0,1] → [0, r_max]`` that parameterises the radial
position along the closed-form Teichmüller geodesic between two
Beltrami coefficients :math:`\\mu_0, \\mu_T` (the SFCs at the two
diffusion endpoints). Combined with
:func:`teichmuller_geodesic`, the head produces a step-dependent
Beltrami coefficient :math:`\\mu_t = \\gamma(\\mu_0, \\mu_T, r_\\psi(t))`
that stays inside the Beltrami unit ball.

Used by the existing ``cold_diffusion`` training strategy when
``training.kspace_cold.schedule_type: teichmuller_adaptive``.

References:
    [9] Gardiner & Lakic, *Quasiconformal Teichmüller Theory*, AMS, 2000.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from spectramr.infrastructure.physics.conformal_geometry import teichmuller_geodesic


class TeichmullerScheduleHead(nn.Module):
    """Two-layer MLP producing ``r(t)`` with ``r(0) = 0`` and ``r(1) = r_max < 1``.

    The endpoints are fixed and only the speed between them is learned: a restoration
    loss is minimised by no degradation at all, so free endpoints would collapse the
    schedule. In log-dilatation ``log K = 2 atanh(r)`` the path is
    ``log K(t) = log K_max * w(t)``, ``w(t) = t + t(1 - t) a(t)``, ``|a| < 1``; ``a = 0`` is
    the constant-speed Teichmüller geodesic and ``t^2 <= w(t) <= 1 - (1 - t)^2`` always.
    """

    def __init__(self, hidden: int = 16, r_max: float = 0.99) -> None:
        super().__init__()
        self.r_max = r_max
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Map ``t[B]`` in ``[0, 1]`` to ``r(t)[B]`` in ``[0, r_max]``."""
        t_in = t.view(-1, 1).to(self.net[0].weight.dtype)
        w = t_in + t_in * (1.0 - t_in) * torch.tanh(self.net(t_in))
        return torch.tanh(math.atanh(self.r_max) * w).squeeze(-1)


def teichmuller_mu_schedule(mu0: torch.Tensor, muT: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Convenience: closed-form ``μ_t`` schedule given per-step ``r``.

    Broadcasts ``r[T]`` against ``mu0, muT[H, W]`` (or any matching
    spatial shape) to produce ``μ_t[T, H, W]``.
    """
    # r[T] → [T, 1, ..., 1] matching mu0's rank.
    r_b = r.to(mu0.dtype)
    while r_b.dim() < mu0.dim() + 1:
        r_b = r_b.unsqueeze(-1)
    # mu0, muT broadcast as [1, *spatial] across the leading T axis.
    return teichmuller_geodesic(mu0.unsqueeze(0), muT.unsqueeze(0), r_b)


__all__ = ["TeichmullerScheduleHead", "teichmuller_mu_schedule"]
