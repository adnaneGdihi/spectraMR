"""Weighted score-matching and denoising objectives of the diffusion strategies."""

from __future__ import annotations

import torch
from torch import nn

from spectramr.models.losses.registry import register_loss


@register_loss("weighted_mse", strategy_only=True, domain="agnostic")
class WeightedMSELoss(nn.Module):
    """``mean(w * (prediction - target) ** 2)`` with a broadcastable weight ``w``."""

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return (weight * (prediction - target).pow(2)).mean()


@register_loss("fisher_quadratic_foreground", strategy_only=True, domain="physics")
class FisherQuadraticForegroundLoss(nn.Module):
    """Foreground mean of ``d^T G d``, ``d = prediction - target`` per manifold point."""

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        metric: torch.Tensor,
        foreground: torch.Tensor,
    ) -> torch.Tensor:
        diff = (prediction - target).unsqueeze(-1)  # [N, d, 1]
        quad = (diff.transpose(-1, -2) @ metric @ diff).squeeze(-1).squeeze(-1)
        fg = foreground.to(quad.dtype)
        return (quad * fg).sum() / fg.sum().clamp_min(1.0)


__all__ = ["FisherQuadraticForegroundLoss", "WeightedMSELoss"]
