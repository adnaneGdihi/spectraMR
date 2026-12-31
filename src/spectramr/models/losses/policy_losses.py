"""Losses of learned sampling and degradation policies."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from spectramr.models.losses.registry import register_loss


@register_loss("sampling_density_penalty", strategy_only=True, domain="agnostic")
class SamplingDensityPenaltyLoss(nn.Module):
    """``(rate - target_rate)^2`` of an expected sampling rate."""

    def forward(self, rate: torch.Tensor, target_rate: float) -> torch.Tensor:
        return (rate - target_rate).pow(2)


@register_loss("gated_entropy_bonus", strategy_only=True, domain="agnostic")
class GatedEntropyBonus(nn.Module):
    """Mean entropy of on/off gates plus each value's entropy weighted by its gate probability."""

    def forward(
        self, gate_entropy: torch.Tensor, value_entropy: torch.Tensor, gate_prob: torch.Tensor
    ) -> torch.Tensor:
        return (gate_entropy + value_entropy * gate_prob).sum(-1).mean()


@register_loss("ppo_clipped_surrogate", strategy_only=True, domain="agnostic")
class PPOClippedSurrogate(nn.Module):
    """Per-entry clipped importance-ratio surrogate (to be maximised)."""

    def forward(
        self,
        log_prob: torch.Tensor,
        old_log_prob: torch.Tensor,
        advantage: torch.Tensor,
        clip: float,
    ) -> torch.Tensor:
        ratio = (log_prob - old_log_prob).exp()
        return torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


@register_loss("actor_critic", strategy_only=True, domain="agnostic")
class ActorCriticLoss(nn.Module):
    """``-mean(surrogate) + value_coef * mse(value, target)``, over the entries of ``weight``."""

    def forward(
        self,
        surrogate: torch.Tensor,
        value: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor | None = None,
        value_coef: float = 0.5,
    ) -> torch.Tensor:
        if weight is None:
            return -surrogate.mean() + value_coef * F.mse_loss(value, target)
        error = (value - target).square()
        count = weight.sum().clamp_min(1.0)
        return (value_coef * (error * weight).sum() - (surrogate * weight).sum()) / count
