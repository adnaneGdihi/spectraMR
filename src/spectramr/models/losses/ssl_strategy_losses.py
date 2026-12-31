"""Stateless self-supervised objectives of the pretraining strategies."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from spectramr.models.losses.registry import register_loss


@register_loss("vicreg_variance_hinge", strategy_only=True, domain="agnostic")
class VICRegVarianceHinge(nn.Module):
    """``mean(clamp(gamma - std(z, dim=0), min=0) ** 2)`` of a ``(B, D)`` embedding."""

    def forward(self, prediction: torch.Tensor, *, gamma: float) -> torch.Tensor:
        std = prediction.std(dim=0)
        return torch.mean(torch.clamp(gamma - std, min=0.0) ** 2)


@register_loss("dino_centred_cross_entropy", strategy_only=True, domain="agnostic")
class DINOCentredCrossEntropy(nn.Module):
    """Cross-view DINO cross-entropy against a centred, sharpened teacher.

    ``prediction`` holds the student logits ``(V * B, K)`` with the ``n_global``
    global views first; ``target`` holds the teacher logits ``(n_global * B, K)``.
    The centre is owned and updated by the caller.
    """

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        center: torch.Tensor,
        teacher_temperature: float,
        student_temperature: float,
        n_global: int,
    ) -> torch.Tensor:
        b = target.shape[0] // n_global
        with torch.no_grad():
            centred = (target - center) / teacher_temperature
            t_prob = F.softmax(centred, dim=-1).view(n_global, b, -1)
        s_logp = F.log_softmax(prediction / student_temperature, dim=-1).view(
            prediction.shape[0] // b, b, -1
        )
        cross = -torch.einsum("qbk,vbk->qv", t_prob, s_logp) / b
        pairs = torch.ones_like(cross)
        pairs[:, :n_global] -= torch.eye(n_global, device=cross.device, dtype=cross.dtype)
        return (cross * pairs).sum() / pairs.sum()
