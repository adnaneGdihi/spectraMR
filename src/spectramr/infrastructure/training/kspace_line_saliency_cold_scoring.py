"""The frame a cold-diffusion rung is scored in, per copy, for the line saliency.

The same steps ``DiffusionTrainingStrategy._compute_validation_metrics`` applies before its
metric computer (a parity test pins the two): decompress, raw coils, physical units, then
the strategy's ``_metric_transform_views``.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["cold_scoring_views"]


def cold_scoring_views(
    strategy: Any, pred: torch.Tensor, target: torch.Tensor, batch_data: Any, scale: Any
) -> Any:
    """The views ``_compute_validation_metrics`` scores a cold rung in: decompressed,
    in raw coils, in physical units, through ``_metric_transform_views``."""
    from spectramr.data.batch_types import align_scale_to_batch
    from spectramr.infrastructure.training.utils.coil_scoring_basis import (
        batch_unwhitener,
        maps_to_raw_basis,
        to_raw_basis,
    )
    from spectramr.infrastructure.training.utils.kspace_view import (
        decompress_scored_against,
        log_scaling_enabled,
    )

    config = strategy.config
    pred = pred.to(target.device)
    n = int(pred.shape[0])
    denom = torch.ones(n, 1, 1, 1, device=pred.device, dtype=pred.dtype)
    if config.data.processing.enable_kspace_normalization:
        denom = align_scale_to_batch(scale, n, field="kspace_scale", device=pred.device)
        denom = denom.to(pred.dtype)
    target, scored = decompress_scored_against(
        target, {"pred": pred}, log_scaled=log_scaling_enabled(config), channel_dim=1
    )
    unwhiten = batch_unwhitener(batch_data, config)
    target, pred = to_raw_basis(target, unwhiten), to_raw_basis(scored["pred"], unwhiten)
    maps_kw: dict[str, torch.Tensor] = {}
    if unwhiten is not None:
        maps = maps_to_raw_basis(strategy._select_batch_compatible_smaps(n), unwhiten)
        if maps is not None:
            maps_kw = {"smaps": maps}
    return strategy._metric_transform_views(
        pred * denom, target * denom, config.validation, **maps_kw
    )
