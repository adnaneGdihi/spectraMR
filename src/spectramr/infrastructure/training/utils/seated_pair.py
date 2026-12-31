"""The pair a step trains on when its generator solves from the measurement (``physics.solvers``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.data.index.solver_items_record import Reference
from spectramr.infrastructure.training.utils.solver_item_scores import scored_pair

__all__ = ["coil_target_metrics", "graded_pair", "item_loss_pair", "known_pair"]


def graded_pair(
    strategy: Any, prediction: torch.Tensor, target: torch.Tensor, batch: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """The pair validation grades: the prediction and target of a network behind solvers live in
    different domains (an image, multi-coil k-space), and one transform owns the step to one."""
    if strategy._fits_maps():
        return known_pair(prediction, target)
    return strategy._apply_metric_transforms(
        prediction, target, strategy.config.validation, batch_data=batch
    )


def coil_target_metrics(
    strategy: Any,
    prediction: torch.Tensor,
    target: torch.Tensor,
    config: Any,
    step: int,
    batch: Any,
) -> dict[str, Any]:
    """The training metrics of an image against the coils it is graded on. The generic path would
    first cut the target's channels to the image's two."""
    if not strategy._training_metrics_due(config, step):
        return {}
    views = strategy._metric_transform_views(
        prediction.detach(), target.detach(), config.metrics, batch_data=batch
    )
    return strategy._score_training_views(views)


def known_pair(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Both sides zero where either holds no value, so such a voxel has no loss and no gradient."""
    known = torch.isfinite(prediction) & torch.isfinite(target)
    return prediction.where(known, 0), target.where(known, 0)


def item_loss_pair(
    outputs: Mapping[str, torch.Tensor],
    reference: torch.Tensor,
    stated: Reference,
    region: torch.Tensor | None,
    up_to: str | None,
    signed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scored pair of an item's primary reference as planes ``[N, 1 or 2, H, W]``.

    ``valid`` speaks for the fit in front, not for the network that fills its gaps, so it bounds the
    score alone.
    """
    given = {name: value for name, value in outputs.items() if name != "valid"}
    value, truth, _ = scored_pair(given, reference, stated, region, up_to, signed)
    pair = known_pair(value, truth)
    # A complex pair comes with its two parts last.
    if reference.is_complex():
        return tuple(x.reshape(-1, *x.shape[-3:]).movedim(-1, 1) for x in pair)  # ty: ignore
    return tuple(x.reshape(-1, 1, *x.shape[-2:]) for x in pair)  # ty: ignore
