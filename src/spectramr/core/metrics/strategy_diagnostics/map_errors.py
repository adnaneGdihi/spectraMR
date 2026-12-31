"""Errors of quantitative tissue maps, and of the contrasts they are fitted from."""

from collections.abc import Sequence
from typing import Any

import torch

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("channel_mean_absolute_error", strategy_only=True)
class ChannelMeanAbsoluteError(BaseMetric):
    """``|p - t|`` averaged over the channels: a ``[B, 1, H, W]`` error map."""

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        return (preds - target).abs().mean(1, keepdim=True)


@register_metric("absolute_z_score", strategy_only=True)
class AbsoluteZScore(BaseMetric):
    r""":math:`|p - t| / \sigma` per voxel, ``std`` the predicted standard deviation."""

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, *, std: Tensor, **_: Any) -> Tensor:
        z = (preds - target).abs()
        return z / std


@register_metric("weighted_multi_map_error", strategy_only=True)
class WeightedMultiMapError(BaseMetric):
    """Per patient, the ``weight``-ed mean ``|p - t|`` over several ``[B, 1, H, W]`` maps.

    ``preds`` and ``target`` are sequences of maps in the same order; ``weight`` carries the
    foreground and any lesion boost. The divisor is floored at 1.
    """

    higher_is_better = False

    def compute_metric(
        self,
        preds: Sequence[torch.Tensor],
        target: Sequence[torch.Tensor],
        *,
        weight: Tensor,
        **_: Any,
    ) -> Tensor:
        total = weight.sum((1, 2, 3)).clamp_min(1.0)
        summed = sum(
            ((p - t).abs() * weight).sum((1, 2, 3)) for p, t in zip(preds, target, strict=True)
        )
        return summed / (len(preds) * total)


@register_metric("channelwise_relative_l2_error", strategy_only=True)
class ChannelwiseRelativeL2Error(BaseMetric):
    r""":math:`\|p - t\| / \max(\|t\|, 10^{-12})` of each ``[B, C]`` item."""

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        error = (preds - target).flatten(2).norm(dim=2)
        return error / target.flatten(2).norm(dim=2).clamp_min(1e-12)
