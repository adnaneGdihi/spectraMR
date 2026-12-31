"""The validation forwards that ``ring_input_noise_gain_*`` reads, and only when declared.

The gain compares the network's pre-DC proposal on the input repetition :math:`y_1` with its
proposal on a second repetition :math:`y_2` of the same slice, at the same rung timestep, mask,
coil maps and conditioning. Pre-DC because data consistency writes the measurement back: hard
DC alone gives :math:`g=1` and a Wiener blend gives :math:`\beta+(1-\beta)g_{net}`, which
says nothing about what the network learned. Both proposals come from one single-step forward
each, beside the scored prediction, so a multistep arm's reverse loop (and its
``last_reverse_stats``) runs once, on :math:`y_1`. :math:`y_2` is ``heldout_a`` (``data.emit_heldout_repetitions``):
registered and phase-aligned onto the input by the loader and normalised with the input's own
scale (``KSpaceNormalizationTransform.KSPACE_KEYS``), and served on two-repetition groups too,
so FLAIR is scored. ``heldout_b`` is never used: it is zero-filled on FLAIR.

An arm that does not declare a gain name pays nothing: :func:`gain_declared` reads the
validation computer's configured names, so no batch field is read and no forward runs.
A declared gain on a generator that does not expose its pre-DC proposal, or on a strategy
whose validation never runs these forwards, is refused when the strategy is built.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.input_noise_gain import INPUT_NOISE_GAIN_METRICS
from spectramr.infrastructure.training.strategies.mixins.utils import masked_measurement
from spectramr.infrastructure.training.strategies.mixins.validation_context import (
    alternate_input,
)
from spectramr.infrastructure.validation.context_metric_routing import configured_metric_names

#: The batch key holding :math:`y_2`.
SECOND_REPETITION_KEY = "heldout_a"


def refuse_unscorable_gain(
    *,
    declared: bool,
    exposes_pre_dc: bool,
    owns_validation: bool,
    own_validation_path: bool,
    names: str = "ring_input_noise_gain_*",
) -> None:
    """Raise when the declared metrics ``names`` could never be scored on this strategy and generator."""
    if not declared:
        return
    reasons = []
    if not exposes_pre_dc:
        reasons.append("the generator exposes no pre-DC proposal (exposes_pre_dc is False)")
    if owns_validation:
        reasons.append("the score-SDE engine owns validation and runs no gain forwards")
    if own_validation_path:
        reasons.append("this strategy overrides the cold-diffusion validation path")
    if reasons:
        raise ValueError(f"{names} is declared, but {'; '.join(reasons)}.")


def pre_dc_proposal(out: Any) -> torch.Tensor:
    """The pre-DC half of a ``return_pre_dc=True`` forward; a bare tensor is a wiring defect."""
    if not (isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], torch.Tensor)):
        raise TypeError(
            f"the generator returned {type(out).__name__} for return_pre_dc=True; the gain "
            "cannot tell its pre-DC proposal from its post-DC output."
        )
    return out[1]


def gain_declared(computer: Any) -> bool:
    """Whether the validation computer is configured with any input-noise-gain name."""
    return bool(set(computer.get_metric_names()) & set(INPUT_NOISE_GAIN_METRICS))


def gain_declared_in(config: Any) -> bool:
    """Whether ``validation.scoring.compute`` lists a gain name (read before the computer exists)."""
    return bool(set(configured_metric_names(config)) & set(INPUT_NOISE_GAIN_METRICS))


def second_measurement(
    batch_data: Any, input_batch: torch.Tensor, mask: torch.Tensor, process: Any
) -> torch.Tensor:
    """``heldout_a`` in ``input_batch``'s layout under the rung's own ``mask``.

    Raises:
        ValueError: the batch carries no ``heldout_a``, or the forward process degrades off
            the sampling grid, where no mask applied to :math:`y_2` reproduces the rung.
    """
    if getattr(process, "degrades_off_grid", False):
        raise ValueError(
            "ring_input_noise_gain_* is declared, but this forward process degrades off the "
            "sampling grid, so the second repetition cannot be measured at the same rung mask."
        )
    second = alternate_input(batch_data, input_batch, key=SECOND_REPETITION_KEY)
    if second is None:
        raise ValueError(
            "ring_input_noise_gain_* is declared, but the validation batch carries no "
            f"{SECOND_REPETITION_KEY!r}; set data.emit_heldout_repetitions: true."
        )
    return masked_measurement(second.to(input_batch.dtype), mask)


def gain_references(
    references: dict[str, torch.Tensor], proposals: tuple[torch.Tensor, torch.Tensor] | None
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """``(model, zero-filled)`` references carrying each one's gain pair.

    The model is scored on its pre-DC proposals, :math:`f(y_1)` as ``gain_first`` and
    :math:`f(y_2)` as ``pred_alt``. The zero-filled baseline, whose :math:`f` is the mask, is
    its own :math:`f(y_1)` and takes ``heldout_a`` (equal to the masked :math:`y_2` on every
    scored bin) as :math:`f(y_2)`, so its gain reads 1. Without proposals both are
    ``references`` unchanged.
    """
    if proposals is None:
        return references, references
    model = {**references, "gain_first": proposals[0], "pred_alt": proposals[1]}
    zero_filled = {**references, "pred_alt": references[SECOND_REPETITION_KEY]}
    return model, zero_filled


__all__ = [
    "SECOND_REPETITION_KEY",
    "gain_declared",
    "gain_declared_in",
    "gain_references",
    "pre_dc_proposal",
    "refuse_unscorable_gain",
    "second_measurement",
]
