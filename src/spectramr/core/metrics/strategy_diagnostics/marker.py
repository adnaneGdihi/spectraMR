"""What a fiducial marker leaves behind after it is erased."""

from typing import Any

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("marker_template_leftover_l2", strategy_only=True)
class MarkerTemplateLeftover(BaseMetric):
    r"""L2 norm of the template ``m`` (``target``) left in ``preds``.

    :math:`|\langle m, y\rangle| / (\|m\|^2 + 10^{-12}) \cdot \|m\|`, averaged over the images ``y``.
    """

    higher_is_better = False
    REQUIRES_MATCHING_SHAPES = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        m = target.reshape(1, -1)
        m_norm = m.norm()
        flat = preds.reshape(-1, m.shape[1])
        leftover = (m.conj() * flat).sum(dim=1).abs() / (m_norm**2 + 1e-12)
        return leftover.mean() * m_norm


@register_metric("relative_change_l2", strategy_only=True)
class RelativeChangeL2(BaseMetric):
    r""":math:`\|p - t\|_2 / (\|t\|_2 + 10^{-12})` per leading item, then averaged."""

    higher_is_better = False

    def compute_metric(self, preds: Image, target: Image, **_: Any) -> Tensor:
        change = (preds - target).flatten(1).norm(dim=1)
        return (change / (target.flatten(1).norm(dim=1) + 1e-12)).mean()
