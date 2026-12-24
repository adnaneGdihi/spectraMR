"""Segmentation overlap scores."""

from typing import Any

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


# Wrappers for simple logic or placeholders
@register_metric("dice")
class Dice(BaseMetric):
    """Computes the Sørensen-Dice coefficient.

    A standalone implementation of the Dice score, measuring the overlap
    between two thresholded (binary) masks. It is a common metric in
    segmentation tasks.

    Attributes:
        No specific instance attributes.
    """

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        # Simple dice implementation to avoid monai dependency if not needed
        smooth = 1e-5
        p = (preds > 0.5).float()
        t = (target > 0.5).float()
        intersection = (p * t).sum()
        return (2.0 * intersection + smooth) / (p.sum() + t.sum() + smooth)


@register_metric("iou")
class IoU(BaseMetric):
    """Computes the Intersection over Union (IoU) or Jaccard Index.

    A standalone metric calculating the area of intersection divided by
    the area of union between binary predictions and targets.

    Attributes:
        No specific instance attributes.
    """

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        smooth = 1e-5
        p = (preds > 0.5).float()
        t = (target > 0.5).float()
        intersection = (p * t).sum()
        union = p.sum() + t.sum() - intersection
        return (intersection + smooth) / (union + smooth)
