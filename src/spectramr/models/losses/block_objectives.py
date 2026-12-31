"""The likelihoods of a model that predicts a distribution for each block of a scan session.

``known`` is 1 where the truth is known; what is unknown is not graded, and a loss without a known
value is zero with a gradient of zero.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from spectramr.models.losses.quantitative_strategy_losses import WeightedResidualMeanLoss
from spectramr.models.losses.registry import register_loss
from spectramr.models.losses.uncertainty_loss import UncertaintyAwareLoss

__all__ = ["LaplaceLikelihoodLoss", "MaskedBCEWithLogitsLoss", "MixtureLikelihoodLoss"]


@register_loss("laplace_likelihood", domain="agnostic", strategy_only=True)
class LaplaceLikelihoodLoss(nn.Module):
    """Negative log likelihood of ``target`` under a Laplace of ``mean`` and ``log_scale``, without the
    constant log 2: the l1 form of the loss ``uncertainty``, whose variance is ``exp(2 log_scale)``."""

    def __init__(self) -> None:
        super().__init__()
        self.likelihood = UncertaintyAwareLoss(base_loss_type="l1")

    def forward(
        self,
        mean: torch.Tensor,
        log_scale: torch.Tensor,
        target: torch.Tensor,
        known: torch.Tensor,
    ) -> torch.Tensor:
        return self.likelihood(mean, target, 2.0 * log_scale, weight=known)


@register_loss("mixture_likelihood", domain="agnostic", strategy_only=True)
class MixtureLikelihoodLoss(nn.Module):
    """Negative log likelihood, per known number, of ``target`` ``[..., D]`` under a mixture of
    ``K`` diagonal Gaussians: ``logits`` ``[..., K]``, ``mean`` and ``log_std`` ``[..., K, D]``."""

    def forward(
        self,
        logits: torch.Tensor,
        mean: torch.Tensor,
        log_std: torch.Tensor,
        target: torch.Tensor,
        known: torch.Tensor,
    ) -> torch.Tensor:
        z = (target.unsqueeze(-2) - mean) * torch.exp(-log_std)
        each = -0.5 * z.square() - log_std - 0.5 * math.log(2.0 * math.pi)
        joint = (each * known.unsqueeze(-2)).sum(-1) + F.log_softmax(logits, dim=-1)
        held = (known.sum(-1) > 0).to(joint.dtype)
        return -(torch.logsumexp(joint, dim=-1) * held).sum() / known.sum().clamp_min(1.0)


@register_loss("masked_bce_with_logits", domain="agnostic", strategy_only=True)
class MaskedBCEWithLogitsLoss(nn.Module):
    """Cross entropy of ``logits`` against ``present`` (0 or 1), over the entries ``known``."""

    def __init__(self) -> None:
        super().__init__()
        self.mean = WeightedResidualMeanLoss()

    def forward(
        self, logits: torch.Tensor, present: torch.Tensor, known: torch.Tensor
    ) -> torch.Tensor:
        return self.mean(
            F.binary_cross_entropy_with_logits(logits, present, reduction="none"), known
        )
