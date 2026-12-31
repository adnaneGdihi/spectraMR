"""Geometric and physical penalties of the training strategies."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from spectramr.models.losses.registry import register_loss


@register_loss("fisher_geodesic_sq", strategy_only=True, domain="physics")
class FisherGeodesicSquaredLoss(nn.Module):
    """``mean(distance(prediction, target) ** 2)`` for a supplied geodesic distance."""

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        distance: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        return (distance(prediction, target) ** 2).mean()


@register_loss("beltrami_coefficient_energy", strategy_only=True, domain="physics")
class BeltramiCoefficientEnergyLoss(nn.Module):
    """``mean(|mu| ** 2)`` of a Beltrami coefficient field."""

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        return mu.abs().pow(2).mean()


@register_loss("trajectory_spacing_l1", strategy_only=True, domain="physics")
class TrajectorySpacingL1Loss(nn.Module):
    """Mean absolute first difference of a coordinate field, averaged over its last two axes."""

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        return (phi.diff(dim=-1).abs().mean() + phi.diff(dim=-2).abs().mean()) * 0.5


@register_loss("sh_laplace_beltrami", strategy_only=True, domain="physics")
class SHLaplaceBeltramiLoss(nn.Module):
    """``mean(weight * coefs ** 2)``; the weight is ``L (L + 1)`` per harmonic order."""

    def forward(self, coefs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return (weight * coefs.pow(2)).mean()


@register_loss("sh_high_order_l1", strategy_only=True, domain="physics")
class SHHighOrderL1Loss(nn.Module):
    """Mean magnitude of the SH coefficients above order 2 (index 6 onwards) on dim 1."""

    def forward(self, coefs: torch.Tensor) -> torch.Tensor:
        return coefs[:, 6:].abs().mean()


@register_loss("trajectory_feasibility_overshoot", strategy_only=True, domain="physics")
class TrajectoryFeasibilityOvershootLoss(nn.Module):
    """Summed squared relative overshoot of gradient and slew, plus slew spectrum comfort.

    ``slew_spectrum`` is the spectrum of ``slew / slew_max`` along dim 1; its upper
    two thirds are penalised with factor 0.1. Unlike ``gradient_hardware_compliance``
    the hinge is per component, relative to the limit, and summed.
    """

    def forward(
        self,
        grad: torch.Tensor,
        slew: torch.Tensor,
        *,
        grad_max: float,
        slew_max: float,
        slew_spectrum: torch.Tensor | None = None,
    ) -> torch.Tensor:
        g_overshoot = torch.relu(grad.abs() / grad_max - 1.0)
        s_overshoot = torch.relu(slew.abs() / slew_max - 1.0)
        feas = g_overshoot.pow(2).sum() + s_overshoot.pow(2).sum()
        if slew_spectrum is not None:
            cutoff = slew_spectrum.shape[1] // 3
            feas = feas + 0.1 * slew_spectrum[:, cutoff:].abs().pow(2).mean()
        return feas


@register_loss("siren_laplacian_energy", strategy_only=True, domain="physics")
class SirenLaplacianEnergyLoss(nn.Module):
    """``mean(lap_real ** 2 + lap_imag ** 2)`` (PINN residual of ``lap S = 0``)."""

    def forward(self, lap_real: torch.Tensor, lap_imag: torch.Tensor) -> torch.Tensor:
        return torch.mean(lap_real**2 + lap_imag**2)


@register_loss("conformal_laplacian_residual", strategy_only=True, domain="image")
class ConformalLaplacianResidualLoss(nn.Module):
    """``mean((lap_pred - exp(-2u) * lap_target) ** 2)`` with conformal factor ``u``."""

    def forward(
        self,
        lap_pred: torch.Tensor,
        lap_target: torch.Tensor,
        *,
        conformal_factor: torch.Tensor,
    ) -> torch.Tensor:
        return (lap_pred - torch.exp(-2.0 * conformal_factor) * lap_target).pow(2).mean()


@register_loss("fisher_trace_penalty", strategy_only=True, domain="physics")
class FisherTracePenaltyLoss(nn.Module):
    """``beta * tr(J) / d``, the information-bottleneck penalty of the acquisition score."""

    def forward(self, trace: torch.Tensor, *, beta: float, dim: int) -> torch.Tensor:
        return beta * trace / max(dim, 1)


__all__ = [
    "BeltramiCoefficientEnergyLoss",
    "ConformalLaplacianResidualLoss",
    "FisherGeodesicSquaredLoss",
    "FisherTracePenaltyLoss",
    "SHHighOrderL1Loss",
    "SHLaplaceBeltramiLoss",
    "SirenLaplacianEnergyLoss",
    "TrajectoryFeasibilityOvershootLoss",
    "TrajectorySpacingL1Loss",
]
