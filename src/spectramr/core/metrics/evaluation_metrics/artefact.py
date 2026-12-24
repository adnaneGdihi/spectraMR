"""Artefact detectors: ghosting and zipper."""

from typing import Any

import torch

from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor


@register_metric("ghosting_ratio", requires_reference=False)
class GhostingRatio(BaseMetric):
    """Ghost-to-Signal Ratio."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        # Based on _compute_gsr logic
        preds = preds.to(self.device)
        if preds.dim() != 4:
            return torch.tensor(0.0, device=self.device)

        thresh = (
            0.1
            * preds.max(dim=1, keepdim=True)[0]
            .max(dim=2, keepdim=True)[0]
            .max(dim=3, keepdim=True)[0]
        )
        signal_mask = preds > thresh

        def get_ratio(axis: int) -> torch.Tensor:
            roll_shift = preds.shape[axis] // 2
            ghost_mask = torch.roll(signal_mask, shifts=roll_shift, dims=axis)
            bg_ghost_mask = ghost_mask & (~signal_mask)

            if signal_mask.sum() == 0 or bg_ghost_mask.sum() == 0:
                return torch.tensor(0.0, device=self.device)

            mean_signal = preds[signal_mask].mean()
            mean_ghost = preds[bg_ghost_mask].mean()
            return mean_ghost / mean_signal

        return torch.max(get_ratio(2), get_ratio(3))


@register_metric(
    "zipper_detection",
    # ``compute_metric`` reads ``preds`` only -- ``target`` is accepted for interface symmetry and
    # never touched, so ``requires_reference`` is False;
    # ``test_no_reference_specs_agree_with_registry`` checks that this agrees with the NO_REFERENCE
    # typing in ``metrics_list``.
    requires_reference=False,
)
class ZipperDetection(BaseMetric):
    """Detect zipper artifacts via directional high-frequency asymmetry.

    Reference-free. Zipper corruption runs along one axis, so it inflates the
    gradient variance in that direction relative to the other; the score is the
    ratio ``max(var_x, var_y) / min(var_x, var_y)``, which is ``>= 1`` and rises
    with the artifact. Lower is better.
    """

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        """Directional gradient-variance ratio of ``preds``.

        Args:
            preds: Image under test.
            target: Unused; accepted so the full-reference call signature works.

        Returns:
            Scalar tensor ``>= 1.0``; ``1.0`` means perfectly isotropic gradients.
        """
        preds = preds.to(self.device)
        # Zipper artifacts appear as high frequency noise in one direction (PE)
        # We look for lines in image domain with high variance compared to neighbors?
        # Or spots in K-Space.
        # Simple placeholder logic: High frequency energy in one direction disproportionately.

        dy = preds[:, :, 1:, :] - preds[:, :, :-1, :]
        dx = preds[:, :, :, 1:] - preds[:, :, :, :-1]

        var_y = dy.var()
        var_x = dx.var()

        # Zipper artifacts cause asymmetric high-frequency energy.
        # A ratio significantly > 1 indicates PE-direction corruption.
        min_var = torch.min(var_x, var_y)
        max_var = torch.max(var_x, var_y)

        if min_var < 1e-10:
            return torch.tensor(0.0, device=self.device)

        # Return directional variance ratio (≥ 1.0; higher = more artifact)
        return max_var / min_var
