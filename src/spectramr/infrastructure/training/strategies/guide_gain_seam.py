"""The validation forwards that ``ring_guide_gain_*`` reads, and only when declared.

The gain compares the network's pre-DC proposal conditioned on the batch's source contrast
with its proposal conditioned on a placebo, that reference rolled by half the validation
batch, at the same rung timestep, mask, coil maps and conditioning. Both are one
single-step forward beside the scored prediction, so an arm that declares no guide-gain name
runs none and a multistep arm's reverse loop runs once.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.guide_gain import GUIDE_GAIN_METRICS
from spectramr.core.metrics.sample_scores import scoring_per_sample
from spectramr.infrastructure.validation.context_metric_routing import configured_metric_names


def guide_declared(computer: Any) -> bool:
    """Whether the validation computer is configured with any guide-gain name."""
    return bool(set(computer.get_metric_names()) & set(GUIDE_GAIN_METRICS))


def guide_declared_in(config: Any) -> bool:
    """Whether ``validation.scoring.compute`` lists a guide-gain name."""
    return bool(set(configured_metric_names(config)) & set(GUIDE_GAIN_METRICS))


def placebo_reference(reference: torch.Tensor | None) -> torch.Tensor | None:
    """``reference`` rolled by half the batch: the guide of a distant slice.

    None for a lone slice under per-slice scoring, which cuts volumes: the scores read NaN.

    Raises:
        ValueError: the batch has no reference, or fewer than two rows to roll.
    """
    if reference is None:
        raise ValueError(
            "ring_guide_gain_* is declared, but the validation batch carries no guide; set "
            "data.pairing.source_layout: separate and model.model_kwargs.reference_channels."
        )
    if reference.shape[0] < 2:
        if scoring_per_sample():
            return None
        raise ValueError(
            "ring_guide_* is declared, but the validation batch holds one slice, so the "
            "placebo guide would be the guide itself; it needs at least two slices, from the "
            "volume depth or validation.loader.batch_size."
        )
    return torch.roll(reference, shifts=reference.shape[0] // 2, dims=0)


def guide_references(
    references: dict[str, torch.Tensor], proposals: tuple[torch.Tensor, torch.Tensor] | None
) -> dict[str, torch.Tensor]:
    """The model's ``references`` with its guide pair; the zero-filled baseline reads no guide."""
    if proposals is None:
        return references
    return {**references, "guide_first": proposals[0], "pred_null_guide": proposals[1]}


__all__ = [
    "guide_declared",
    "guide_declared_in",
    "guide_references",
    "placebo_reference",
]
