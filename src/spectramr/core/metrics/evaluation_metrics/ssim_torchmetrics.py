"""Multi-scale SSIM and UQI, both backed by torchmetrics."""

from typing import Any

import torch

from spectramr.core.metrics.data_range_contract import QuantileScaleContract
from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.evaluation_metrics.image_data_range import resolve_image_data_range
from spectramr.core.metrics.evaluation_metrics.torchmetrics_gate import (
    _require_torchmetrics,
    torchmetrics_available,
)
from spectramr.core.metrics.outcome import MetricNotApplicableError, NotApplicableReason
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("ms_ssim")
class MSSSIM(BaseMetric):
    """Multi-scale SSIM (torchmetrics), on the same data range SSIM resolves."""

    def compute_metric(
        self,
        preds: Image,
        target: Image,
        data_range: float | None = None,
        scale_contract: QuantileScaleContract | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """MS-SSIM; ``data_range`` / ``scale_contract`` as in :func:`resolve_image_data_range`."""
        preds = preds.to(self.device)
        target = target.to(self.device)
        if not torchmetrics_available():
            _require_torchmetrics("ms_ssim")
        from torchmetrics.functional.image import multiscale_structural_similarity_index_measure

        # 5-D input is scored with a 3-D window and pooled on every spatial axis, so the
        # floor binds all of them; torchmetrics' own check reads only the last two.
        from spectramr.core.metrics.regions.eligibility import min_side_for

        floor = min_side_for("ms_ssim")
        spatial = tuple(preds.shape[-3:] if preds.ndim == 5 else preds.shape[-2:])
        if min(spatial) < floor:
            raise MetricNotApplicableError(
                "ms_ssim",
                NotApplicableReason.IMAGE_TOO_SMALL_FOR_METRIC,
                f"spatial extent {spatial} is below the {floor} px/side floor of five "
                "dyadic scales with an 11-tap window",
            )
        # The stabilising constants are (k * data_range)^2: a hard-coded 1.0 on
        # [-1, 1] data quartered them and ignored a declared `metrics.data_range`.
        dr = resolve_image_data_range(
            target, data_range, metric_name="ms_ssim", contract=scale_contract
        )
        return multiscale_structural_similarity_index_measure(preds, target, data_range=float(dr))


@register_metric("uqi")
class UQI(BaseMetric):
    """Wrapper for UQI."""

    def __init__(self, device: str | torch.device = "cpu"):
        """Construct the torchmetrics UQI backbone ONCE and cache it.

        Mirrors :class:`MSSSIM`: build the ``UniversalImageQualityIndex``
        module a single time instead of re-allocating it per call.
        """
        super().__init__(device)
        self._impl = None
        if torchmetrics_available():
            from torchmetrics.image import UniversalImageQualityIndex

            self._impl = UniversalImageQualityIndex().to(self.device)

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)
        if self._impl is not None:
            impl = self._impl.to(preds.device)
            return impl(preds, target)
        _require_torchmetrics("uqi")
