"""Losses of the quantitative-mapping, multi-acquisition and marker-anchored strategies."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from spectramr.models.losses.registry import register_loss


@register_loss("noise_gated_anchor_l1", strategy_only=True, domain="agnostic")
class NoiseGatedAnchorL1Loss(nn.Module):
    """``mean(beta * |mask * (estimate - target)|)``."""

    def forward(
        self,
        estimate: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        return (beta * (mask * (estimate - target)).abs()).mean()


@register_loss("weighted_residual_mean", strategy_only=True, domain="agnostic")
class WeightedResidualMeanLoss(nn.Module):
    """Sum of ``residual * weight`` over the sum of the weights (floored at 1)."""

    def forward(self, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return (residual * weight).sum() / weight.sum().clamp_min(1.0)


@register_loss("task_uncertainty_weighting", strategy_only=True, domain="agnostic")
class TaskUncertaintyWeighting(nn.Module):
    """``0.5 * exp(-2 s) * L + s * held`` for a task with learned log sigma ``s``."""

    def forward(
        self, task_loss: torch.Tensor, log_sigma: torch.Tensor, held: torch.Tensor
    ) -> torch.Tensor:
        return 0.5 * torch.exp(-2.0 * log_sigma) * task_loss + log_sigma * held


@register_loss("relative_kspace_residual", strategy_only=True, domain="kspace")
class RelativeKSpaceResidualLoss(nn.Module):
    """``[B, M]``: ``||predicted - measured|| / ||measured||`` over coils and k-space."""

    def forward(self, predicted: torch.Tensor, measured: torch.Tensor) -> torch.Tensor:
        def norm(x: torch.Tensor) -> torch.Tensor:
            return x.abs().square().sum((-3, -2, -1)).clamp_min(1e-18).sqrt()

        return norm(predicted - measured) / norm(measured)


def power_residual(
    render: torch.Tensor,
    xk: torch.Tensor,
    yk: torch.Tensor,
    power: torch.Tensor,
    *,
    gain2: torch.Tensor | None = None,
    signal_floor: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked ``(g r)^2 - (M_b^2 - P)`` for one contrast, and its input-built mask.

    Args:
        render: ``(B, 1, H, W)`` render of the contrast.
        xk: ``(B, 1, H, W)`` input repetition: builds the mask and, with ``gain2`` None,
            the closed-form power-domain gain.
        yk: ``(B, 1, H, W)`` independent target repetition.
        power: ``(B,)`` expected noise power ``P = f C`` of the target series.
        gain2: a known squared gain (calibrated mode); None fits it on the input.
    """
    power = power.to(yk).view(-1, 1, 1, 1)  # device and dtype of the images
    w = (xk > signal_floor).to(render.dtype)
    if gain2 is None:
        gain2 = power_gain2(render, xk, power, w)
    return (gain2 * render * render - (yk**2 - power)) * w, w


def power_gain2(
    render: torch.Tensor, xk: torch.Tensor, power: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """``(B, 1, 1, 1)`` squared gain fitted to the INPUT repetition in the power domain.

    A magnitude fit to the input would inherit its noise bias and push the predicted
    power up by about ``P``.
    """
    r2 = render * render
    power = power.to(xk).view(-1, 1, 1, 1)
    num = (r2 * (xk**2 - power) * w).flatten(1).sum(1)
    return (num / (r2 * r2 * w).flatten(1).sum(1).clamp_min(1e-12)).view(-1, 1, 1, 1)


@register_loss("repetition_power_residual", strategy_only=True, domain="image")
class RepetitionPowerResidualLoss(nn.Module):
    """Masked mean of the squared :func:`power_residual`, in magnitude units (delta method)."""

    def forward(
        self,
        render: torch.Tensor,
        xk: torch.Tensor,
        yk: torch.Tensor,
        power: torch.Tensor,
        *,
        gain2: torch.Tensor | None = None,
        signal_floor: float = 3.0,
    ) -> torch.Tensor:
        resid, w = power_residual(render, xk, yk, power, gain2=gain2, signal_floor=signal_floor)
        p = power.to(xk).view(-1, 1, 1, 1)
        scale = 2.0 * (xk * xk - p).clamp_min(signal_floor**2).sqrt()
        return (resid / scale).pow(2).sum() / w.sum().clamp_min(1.0)


@register_loss("gain_ratio_prior", strategy_only=True, domain="agnostic")
class GainRatioPriorLoss(nn.Module):
    """``weight * mean_images sum_ratios ((log ratio - log median) / std_log)^2`` of ``(B, K)`` gains."""

    def forward(
        self,
        gains: torch.Tensor,
        log_median: torch.Tensor,
        std_log: torch.Tensor,
        weight: float,
    ) -> torch.Tensor:
        g = gains.clamp_min(1e-12)
        log_ratio = torch.log(g[:, 1:]) - torch.log(g[:, :1])
        z = (log_ratio - log_median.to(g)) / std_log.to(g)
        return weight * z.pow(2).sum(1).mean()


@register_loss("super_nyquist_decorrelation", strategy_only=True, domain="agnostic")
class SuperNyquistDecorrelationLoss(nn.Module):
    """``mean(1 - rho)`` over the named columns of a ``(B, bands)`` transfer."""

    def forward(self, rho: torch.Tensor, bands: Sequence[int]) -> torch.Tensor:
        return (1.0 - rho[:, list(bands)]).mean()
