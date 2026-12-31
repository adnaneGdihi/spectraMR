"""Stateless regularisers that training strategies add to their objective."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from spectramr.models.losses.registry import register_loss


@register_loss("one_sided_hinge", strategy_only=True, domain="agnostic")
class OneSidedHingeLoss(nn.Module):
    """``mean(relu(prediction - target))``: penalises only the excess over ``target``."""

    def forward(self, prediction: torch.Tensor, target: torch.Tensor | float = 0.0) -> torch.Tensor:
        return torch.mean(F.relu(prediction - target))


@register_loss("mean_nuclear_norm", strategy_only=True, domain="agnostic")
class MeanNuclearNormLoss(nn.Module):
    """Sum of singular values divided by the number of frames they were taken over."""

    def forward(self, singular_value_sum: torch.Tensor, *, n_frames: int) -> torch.Tensor:
        return singular_value_sum / n_frames


@register_loss("through_plane_isotropy", strategy_only=True, domain="image")
class ThroughPlaneIsotropyLoss(nn.Module):
    """``(through-plane TV - mean in-plane TV) ** 2`` of a ``(B, C, *, *, *)`` volume."""

    def forward(self, prediction: torch.Tensor, *, tp_dim: int = 2) -> torch.Tensor:
        if prediction.dim() != 5:
            raise ValueError(
                f"slice_to_volume isotropy prior expects a 5-D volume "
                f"(B, C, D, H, W); got {tuple(prediction.shape)}"
            )
        gz = prediction.diff(dim=tp_dim).abs().mean()
        gh, gw = (prediction.diff(dim=d).abs().mean() for d in (2, 3, 4) if d != tp_dim)
        in_plane = 0.5 * (gh + gw)
        return (gz - in_plane).pow(2)


@register_loss("temporal_difference_energy", strategy_only=True, domain="agnostic")
class TemporalDifferenceEnergyLoss(nn.Module):
    """``mean((x[t+1] - x[t]) ** 2)`` with time on axis 0."""

    def forward(self, prediction: torch.Tensor) -> torch.Tensor:
        return prediction.diff(dim=0).pow(2).mean()


@register_loss("second_difference_energy", strategy_only=True, domain="agnostic")
class SecondDifferenceEnergyLoss(nn.Module):
    """Mean squared second difference along the last axis."""

    def forward(self, prediction: torch.Tensor) -> torch.Tensor:
        return prediction.diff().diff().pow(2).mean()


@register_loss("masked_l1", strategy_only=True, domain="agnostic")
class MaskedL1Loss(nn.Module):
    """``sum(w * |prediction - target|) / max(sum(w), 1)`` for a caller-supplied weight."""

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor, *, weights: torch.Tensor
    ) -> torch.Tensor:
        return (prediction - target).abs().mul(weights).sum() / weights.sum().clamp_min(1.0)
