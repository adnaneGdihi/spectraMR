"""The scored pair of a fit: its maps and their references over the voxels finite in both."""

from __future__ import annotations

from collections.abc import Collection

import torch

from spectramr.infrastructure.training.utils.support_metrics import ValidVoxelViews
from spectramr.models.generators.classical_recon_volumes import (
    MEAN_FREE_MAPS,
    without_region_mean,
)

__all__ = ["fitted_map_views"]


def fitted_map_views(
    pred: torch.Tensor, target: torch.Tensor, target_maps: Collection[str]
) -> ValidVoxelViews:
    """Fitted maps ``[B, M, H, W]`` are in physical units already, so no transform.

    A map known up to a constant is scored per volume, with the mean over the scored voxels
    removed from both sides. It comes as ``[B, 1, H, W, D]`` or as one volume's slices.
    """
    if not MEAN_FREE_MAPS & set(target_maps) or pred.shape != target.shape:
        return ValidVoxelViews(pred, target)  # Which refuses a shape mismatch by itself.
    if pred.ndim == 4:
        pred, target = pred.transpose(0, 1), target.transpose(0, 1)
    region = torch.isfinite(pred) & torch.isfinite(target)
    return ValidVoxelViews(without_region_mean(pred, region), without_region_mean(target, region))
