"""Where a prediction's unmeasured bins and magnitudes sit against the target's."""

from typing import Any

import torch

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("unmeasured_bin_change_ratio", strategy_only=True)
class UnmeasuredBinChangeRatio(BaseMetric):
    r""":math:`\|(\hat x - x_t)(1-M_t)A\| / \|target (1-M_t)A\|`, the identity-collapse statistic.

    ~0 when the prediction copies ``x_t`` on the unmeasured bins, ~1 for an independent one.
    ``acquired`` is the ``[B, 1, H, W]`` acquired-line plane ``A``; ``None`` means every bin.
    """

    higher_is_better = True

    def compute_metric(
        self,
        preds: Image,
        target: Image,
        *,
        x_t: Tensor,
        mask: Tensor,
        acquired: Tensor | None = None,
        **_: Any,
    ) -> Tensor:
        region = 1.0 - mask.float()
        if acquired is not None:
            region = region * acquired
        return torch.linalg.vector_norm((preds - x_t) * region) / torch.linalg.vector_norm(
            target * region
        )


@register_metric("magnitude_energy_ratio", strategy_only=True)
class MagnitudeEnergyRatio(BaseMetric):
    r""":math:`\sum|p|^2 / \max(\sum|t|^2, \epsilon)` in float32; 1 is an honest scale."""

    higher_is_better = True
    REQUIRES_MATCHING_SHAPES = False

    def compute_metric(
        self, preds: Image, target: Image, *, eps: float = 1e-12, **_: Any
    ) -> Tensor:
        pred_energy = preds.abs().pow(2).sum().float()
        target_energy = target.abs().pow(2).sum().float()
        return pred_energy / target_energy.clamp(min=eps)


@register_metric("least_squares_gain", strategy_only=True)
class LeastSquaresGain(BaseMetric):
    r""":math:`\arg\min_a \|a|p| - |t|\|^2`; above 1 the prediction is under-scaled by it."""

    higher_is_better = False
    REQUIRES_MATCHING_SHAPES = False

    def compute_metric(
        self, preds: Image, target: Image, *, eps: float = 1e-12, **_: Any
    ) -> Tensor:
        pred_mag = preds.abs()
        pred_energy = pred_mag.pow(2).sum().float()
        return (pred_mag * target.abs()).sum().float() / pred_energy.clamp(min=eps)
