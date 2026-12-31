"""Errors of an estimated physical quantity against its reference."""

from typing import Any

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("mean_signed_error", strategy_only=True)
class MeanSignedError(BaseMetric):
    r""":math:`\overline{p - t}`. A signed diagnostic: closest to 0 is best, so never a monitor."""

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        return (preds - target).mean()


@register_metric("signed_relative_gain_error", strategy_only=True)
class SignedRelativeGainError(BaseMetric):
    r""":math:`p / t - 1` of a measured gain ``p`` against its predicted value ``t``."""

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        return preds / target - 1.0


@register_metric("value_standard_deviation", strategy_only=True, requires_reference=False)
class ValueStandardDeviation(BaseMetric):
    """Unbiased standard deviation of the values of ``preds``; ``target`` is not read."""

    higher_is_better = False

    def forward(self, preds: Image, target: Image | None = None, **_: Any) -> Tensor:
        return preds.std()


@register_metric("trajectory_endpoint_distance", strategy_only=True)
class TrajectoryEndpointDistance(BaseMetric):
    """Mean Euclidean distance between the last points of ``[..., N, D]`` trajectories."""

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        return (preds[..., -1, :] - target[..., -1, :]).norm(dim=-1).mean()


@register_metric("lumen_velocity_rmse", strategy_only=True)
class LumenVelocityRmse(BaseMetric):
    """RMSE of a ``[B, n_dir, T, *spatial]`` velocity error map ``preds`` inside a lumen.

    ``target`` is the lumen mask ``[B, 1, 1 or T, *spatial]``; one phase serves every ``T``.
    """

    higher_is_better = False
    REQUIRES_MATCHING_SHAPES = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        each = preds.shape[1] * (preds.shape[2] // target.shape[2])
        # 0/0 = NaN when a slice misses the vessel; the loop drops NaN per key.
        return ((preds.pow(2) * target).sum() / (target.sum() * each)).sqrt()
