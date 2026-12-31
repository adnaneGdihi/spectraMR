"""Ratios of two already-reduced quantities, and of the reductions behind them."""

from typing import Any

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("offset_quotient", strategy_only=True)
class OffsetQuotient(BaseMetric):
    r""":math:`p / (t + 10^{-8})` of two scalars (detail energy of prediction and target)."""

    higher_is_better = True

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        return preds / (target + 1e-8)


@register_metric("floored_quotient", strategy_only=True)
class FlooredQuotient(BaseMetric):
    r""":math:`p / \max(t, 10^{-12})` of two Python floats accumulated over a pass."""

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        return preds / max(target, 1e-12)


@register_metric("sum_squared_error", strategy_only=True)
class SumSquaredError(BaseMetric):
    r""":math:`\sum (p - t)^2`, the pooled numerator or denominator of an error ratio."""

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        return (preds - target).pow(2).sum()


@register_metric("path_length_chord_ratio", strategy_only=True)
class PathLengthChordRatio(BaseMetric):
    """Length of an ODE path over the straight line from ``target`` (start) to ``preds`` (end).

    Returns one ratio per batch item; 1 is a straight path.
    """

    higher_is_better = False

    def compute_metric(
        self, preds: Image, target: Image, *, path_length: Tensor, **_: Any
    ) -> Tensor:
        chord = (preds - target).flatten(1).norm(dim=1).clamp_min(1e-12)
        return path_length / chord
