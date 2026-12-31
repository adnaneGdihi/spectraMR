"""``validation.scoring.coil_support_metrics``: the image metrics inside the coil-map support.

The support of a slice is :func:`coil_support` of its batch's coil maps, on the scoring grid: the
floor of the SENSE combine. It is read from the maps alone, never from a model output, so every
model and the zero-filled input are scored on the same pixels.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.coil_sensitivity import coil_support
from spectramr.infrastructure.training.utils.support_metrics import (
    SUPPORT_EXACT_METRICS,
    known_sample_means,
    support_samples,
)

from .validation_measurement import coil_maps

__all__ = ["coil_support_scores"]

_KNOB = "validation.scoring.coil_support_metrics"


def coil_support_scores(
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]], batch_data: Any, computer: Any
) -> dict[str, float]:
    """``<prefix><metric>`` for each ``prefix: (magnitude, target magnitude)`` of ``pairs``.

    The arm's configured metrics among :data:`SUPPORT_EXACT_METRICS`, with its data range.
    """
    names = [n for n in SUPPORT_EXACT_METRICS if n in set(computer.get_metric_names())]
    if not names or computer.data_range is None:
        raise ValueError(
            f"{_KNOB} scores {list(SUPPORT_EXACT_METRICS)} with one fixed data range: declare at "
            "least one of them in metrics.compute, and data.processing.data_range."
        )
    first = next(iter(pairs.values()))[0]
    maps, _ = coil_maps(batch_data, first)
    if maps is None:
        raise ValueError(f"{_KNOB} is on but the validation batch carries no coil maps.")
    support = coil_support(maps)
    columns: dict[str, torch.Tensor] = {}
    for prefix, (image, target) in pairs.items():
        if image.shape != target.shape or image.shape[1:] != support.shape[1:]:
            raise ValueError(
                f"{_KNOB}: scored image {tuple(image.shape)}, target {tuple(target.shape)} and "
                f"coil-map support {tuple(support.shape)} must share one single-channel grid."
            )
        scores = support_samples(
            image, target, support, data_range=computer.data_range, names=names
        )
        columns |= {prefix + name: value for name, value in scores.items()}
    return known_sample_means(list(columns), torch.stack(list(columns.values()), dim=1).double())
