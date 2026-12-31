"""How far a model's output moves when one of its inputs changes."""

from typing import Any

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric, shared_metric
from spectramr.core.types import Image, Tensor


@register_metric("relative_output_change", strategy_only=True)
class RelativeOutputChange(BaseMetric):
    r""":math:`\overline{|t - p|} / \max(\overline{|t|}, 10^{-8})`, ``t`` the reference output."""

    higher_is_better = True

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        denom = target.abs().mean().clamp_min(1e-8)
        return (target - preds).abs().mean() / denom


@register_metric("symmetric_relative_output_change", strategy_only=True)
class SymmetricRelativeOutputChange(BaseMetric):
    r""":math:`\overline{|p - t|} / ((\overline{|p|} + \overline{|t|}) / 2 + 10^{-8})`."""

    higher_is_better = True

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        denom = 0.5 * (preds.abs().mean() + target.abs().mean()) + 1e-8
        return (preds - target).abs().mean() / denom


@register_metric("conditioning_sensitivity_lower_bound", strategy_only=True)
class ConditioningSensitivityLowerBound(BaseMetric):
    r""":math:`\delta - \epsilon_{fid} - \epsilon_{id}`, the floor of :math:`\|G(x;t) - G(x;s)\|`.

    ``preds`` is the render at the target condition, ``identity`` the render at the source
    condition; each term is a mean absolute error.
    """

    higher_is_better = True

    def compute_metric(
        self,
        preds: Image,
        target: Image,
        *,
        source: Tensor,
        identity: Tensor,
        **_: Any,
    ) -> Tensor:
        mae = shared_metric("mae", preds.device)
        return mae(target, source) - mae(preds, target) - mae(identity, source)
