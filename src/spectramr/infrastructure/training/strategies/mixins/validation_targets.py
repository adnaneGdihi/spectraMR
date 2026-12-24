"""Scoring one validation prediction against every other repetition (``all_other_reps``).

Under ``data.val_target_mode: all_other_reps`` the input is repetition 0 and the loader
publishes two references: ``target`` (repetition 1) and ``target_alt`` (repetition 2,
zero-filled on a two-repetition group, which ``target_alt_present`` flags). Each reference
metric is scored once per target and averaged per input, then over inputs:

* slot 0 is the unchanged scoring call against ``target``; it alone emits reports;
* slot 1 scores the same prediction against ``target_alt`` with no reports. On a row
  without a second repetition the slot-1 reference is ``target`` itself, so that row pools
  to its one target and the batch needs no row subsetting;
* ``val_<m>`` and ``val_zf_<m>`` become the mean of the two slots for every configured
  metric registered ``requires_reference``; ``val_<m>_tgt1`` and ``val_<m>_tgt2`` keep the
  slots. ``val_zf_delta_<m>`` is re-taken from the pooled pair. Every other key is slot 0's.

The pooled value is the per-input mean exactly for a metric that is a mean over rows. The
key set depends on the config only, never on the batch, because the DDP reduce packs keys
by position. Any other ``val_target_mode`` scores slot 0 alone, byte-identical to before.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

from spectramr.config.schemas.target_composition_rules import ALL_OTHER_REPS
from spectramr.core.metrics.outcome import NotApplicableSample, first_not_applicable
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.data.batch_types import read_batch_field
from spectramr.data.stage_common.stage_keys import FULL_COIL_REFERENCE_KEY
from spectramr.infrastructure.training.strategies.mixins.validation_context import (
    batch_tensor,
    heldout_presence,
    repetition_like,
)

__all__ = [
    "ALT_PRESENT_KEY",
    "ALT_TARGET_KEY",
    "TARGET_SUFFIXES",
    "pool_target_scores",
    "pooled_reference_names",
    "score_validation_targets",
    "scores_every_other_repetition",
    "second_target",
]

ALT_TARGET_KEY = "target_alt"
ALT_PRESENT_KEY = "target_alt_present"
#: The per-target columns: slot 0 (``target``) and slot 1 (``target_alt``).
TARGET_SUFFIXES = ("_tgt1", "_tgt2")
#: The stashes the scoring seam pops at entry that slot 1 needs again: the rung's mask,
#: its zero-filled measurement and its acquired plane. Ensemble, residual, calibration
#: and gain stay with slot 0, whose numbers alone are reported for them.
_RESTASHED = ("_rung_mask", "_zf_measurement", "_rung_acquired")


def scores_every_other_repetition(config: Any) -> bool:
    """Whether the arm declares ``data.val_target_mode: all_other_reps``."""
    data = getattr(config, "data", None)
    mode = getattr(data, "val_target_mode", None)
    return str(getattr(mode, "value", mode)) == ALL_OTHER_REPS


def pooled_reference_names(names: Iterable[str]) -> tuple[str, ...]:
    """The configured metric names scored against a reference, so pooled over the targets."""
    return tuple(name for name in names if MetricsRegistry.requires_reference(name))


def second_target(batch_data: Any, target: torch.Tensor) -> torch.Tensor:
    """``target_alt`` in ``target``'s layout, with ``target`` on rows that have no second one.

    Raises:
        ValueError: the batch carries no ``target_alt`` or no ``target_alt_present``.
    """
    alt = repetition_like(batch_data, ALT_TARGET_KEY, target)
    present = heldout_presence(batch_data, target, key=ALT_PRESENT_KEY)
    if alt is None or present is None:
        missing = ALT_TARGET_KEY if alt is None else ALT_PRESENT_KEY
        raise ValueError(
            f"val_target_mode all_other_reps scores every other repetition, but the "
            f"validation batch carries no {missing!r}; the loader publishes it only under "
            "that mode, so this batch did not come from the declared split."
        )
    rows = present.to(torch.bool).reshape(-1, *([1] * (target.dim() - 1)))
    return torch.where(rows.to(target.device), alt.to(target.dtype), target)


def _pooled(first: float, second: float) -> float:
    """Mean of the two scores; a not-applicable one leaves the other, as a row with no second
    repetition (slot 1 is slot 0) already pools to its single target."""
    if isinstance(first, NotApplicableSample):
        return first if isinstance(second, NotApplicableSample) else second
    return first if isinstance(second, NotApplicableSample) else (first + second) / 2.0


def pool_target_scores(
    first: Mapping[str, float], second: Mapping[str, float], names: Iterable[str]
) -> dict[str, float]:
    """Slot 0's dict with each reference metric pooled over the two targets.

    Raises:
        KeyError: a pooled key slot 0 scored and slot 1 did not.
    """
    out = dict(first)
    for name in names:
        for key in (f"val_{name}", f"val_zf_{name}"):
            if key not in first:
                continue
            if key not in second:
                raise KeyError(f"{key} was scored against target but not against target_alt.")
            out[key] = _pooled(first[key], second[key])
            if key == f"val_{name}":
                out[key + TARGET_SUFFIXES[0]] = first[key]
                out[key + TARGET_SUFFIXES[1]] = second[key]
        delta = f"val_zf_delta_{name}"
        if delta in first and f"val_{name}" in out and f"val_zf_{name}" in out:
            marked = first_not_applicable(out[f"val_{name}"], out[f"val_zf_{name}"])
            out[delta] = (
                marked if marked is not None else out[f"val_{name}"] - out[f"val_zf_{name}"]
            )
    return out


def _target_is_prepared_as_the_alternate(strategy: Any, batch_data: Any) -> None:
    """Raise unless ``target_alt`` reaches scoring through the path ``target`` took.

    ``target`` crossed ``_prepare_validation_data``; ``target_alt`` is read off the batch
    as the held-out repetitions are. The two agree only when the loader normalised both
    on one scale and no ``pre_loss_target`` chain rewrote the target. A full-coil reference
    (``eval_keep_reference: full``) is read off the batch for repetition 1 alone, so slot 1
    would score repetition 1 again: refused.
    """
    if batch_tensor(batch_data, FULL_COIL_REFERENCE_KEY) is not None:
        raise ValueError(
            "val_target_mode all_other_reps: the batch carries a full-coil reference "
            "(eval_keep_reference: full), which exists for target only; target_alt would be "
            "scored against repetition 1 again."
        )
    if any((getattr(strategy, "adapter_chains", None) or {}).get("pre_loss_target") or ()):
        raise ValueError(
            "val_target_mode all_other_reps: a pre_loss_target adapter chain rewrites "
            "target but not target_alt, so the two targets would be scored on different paths."
        )
    processing = strategy.config.data.processing
    if not processing.enable_kspace_normalization:
        return
    scale = read_batch_field(batch_data, "kspace_scale")
    if not strategy._batch_is_already_normalized(batch_data, scale, 0):
        raise ValueError(
            "val_target_mode all_other_reps: this batch was not normalised by the loader, "
            "so the strategy rescaled target alone and target_alt would sit on another scale."
        )


def score_validation_targets(
    strategy: Any,
    score: Callable[..., dict[str, float]],
    hr_fakes: torch.Tensor,
    target_batch: torch.Tensor,
    batch_data: Any,
    *args: Any,
    **kwargs: Any,
) -> dict[str, float]:
    """``score(hr_fakes, target, *args, batch_data=..., **kwargs)`` pooled over every target.

    ``score`` is the strategy's ``_compute_validation_metrics``. Outside ``all_other_reps``
    it is called once, unchanged.
    """
    if not scores_every_other_repetition(strategy.config):
        return score(hr_fakes, target_batch, *args, batch_data=batch_data, **kwargs)
    _target_is_prepared_as_the_alternate(strategy, batch_data)
    alternate = second_target(batch_data, target_batch)
    stashed = {name: getattr(strategy, name, None) for name in _RESTASHED}
    first = score(hr_fakes, target_batch, *args, batch_data=batch_data, **kwargs)
    computer = strategy.validation_metrics_computer
    not_applicable = dict(getattr(computer, "last_not_applicable", None) or {})
    for name, value in stashed.items():
        setattr(strategy, name, value)
    with computer.suspend_summary():
        second = score(
            hr_fakes, alternate, *args, batch_data=batch_data, **{**kwargs, "emit_reports": False}
        )
    if hasattr(computer, "last_not_applicable"):
        computer.last_not_applicable = not_applicable
    return pool_target_scores(first, second, pooled_reference_names(computer.get_metric_names()))
