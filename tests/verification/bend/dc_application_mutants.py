"""Planted Python mutants of the DC application gate, one per route the law set names.

Each takes pytest's ``monkeypatch`` and breaks one route of the live code; the
differential test asserts the proven model disagrees with every one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.mixins import reconstruction as mixin
from spectramr.infrastructure.training.strategies.reconstruction import ReconstructionStepMixin
from spectramr.infrastructure.training.strategies.ssdu_strategy import SSDUReconstructionStrategy
from spectramr.infrastructure.training.strategy_helpers import StrategyInitializationHelper

_init_dc = StrategyInitializationHelper.initialize_data_consistency
_context = mixin.ReconstructionMixin._prepare_batch_context_reconstruction


def _reference_first(mp: Any) -> None:
    """The fully sampled ``kspace`` read before the measurement."""
    mp.setitem(mixin.AUX_KEY_MAPPING, "measured_kspace", ("kspace", "measured_kspace"))


def _default_ones_mask(mp: Any) -> None:
    """An absent mask replaced by all ones, so the layer runs on a mask nobody acquired."""

    def context(self: Any, input_batch: torch.Tensor, target_batch: torch.Tensor, **kw: Any):
        batch = kw.get("batch")
        if isinstance(batch, dict) and batch.get("mask") is None:
            kw["batch"] = {**batch, "mask": torch.ones_like(input_batch)}
        return _context(self, input_batch, target_batch, **kw)

    mp.setattr(mixin.ReconstructionMixin, "_prepare_batch_context_reconstruction", context)


def _missing_input_skipped(mp: Any) -> None:
    """A declared DC with no mask or measurement silently skipped, as before the refusal."""

    def context(self: Any, input_batch: torch.Tensor, target_batch: torch.Tensor, **kw: Any):
        try:
            return _context(self, input_batch, target_batch, **kw)
        except ConfigurationError:
            return {"lr": input_batch, "hr": target_batch, "use_dc": False}

    mp.setattr(mixin.ReconstructionMixin, "_prepare_batch_context_reconstruction", context)


def _train_only(mp: Any) -> None:
    """Validation graded on the bare context: DC applied only in training."""
    mp.setattr(ReconstructionStepMixin, "validation_batch_context", lambda self, *a, **k: None)


def _unconsumed_dropped(mp: Any) -> None:
    """A declared DC with no consumer silently switched off instead of refused."""
    mp.setattr(
        StrategyInitializationHelper,
        "refuse_unconsumed_data_consistency",
        staticmethod(lambda strategy, gen: None),
    )


def _declared_off_applied(mp: Any) -> None:
    """The generator's layer reused whatever the arm declared."""

    def init(strategy: Any, use_dc: bool = True, **kw: Any) -> None:
        _init_dc(strategy, use_dc=True, **kw)

    mp.setattr(StrategyInitializationHelper, "initialize_data_consistency", staticmethod(init))


def _input_never_measured(mp: Any) -> None:
    """The k-space model input never taken as the measurement."""

    def context(self: Any, input_batch: torch.Tensor, target_batch: torch.Tensor, **kw: Any):
        ctx = _context(self, input_batch, target_batch, **kw)
        if ctx.get("measured_kspace") is input_batch:
            ctx["measured_kspace"], ctx["use_dc"] = None, False
        return ctx

    mp.setattr(mixin.ReconstructionMixin, "_prepare_batch_context_reconstruction", context)


def _delegating_step_drops_the_context(mp: Any) -> None:
    """An override that hands the scorer an empty context, so its declared DC is off in silence."""

    def validation_step(self: Any, input_batch: Any, target_batch: Any, **kw: Any) -> Any:
        parent = super(SSDUReconstructionStrategy, self)
        return parent.validation_step(input_batch, target_batch, **{**kw, "batch_context": {}})

    mp.setattr(SSDUReconstructionStrategy, "validation_step", validation_step)


MUTANTS: dict[str, Callable[[Any], None]] = {
    "reference_first": _reference_first,
    "default_ones_mask": _default_ones_mask,
    "missing_input_skipped": _missing_input_skipped,
    "dc_applied_only_in_training": _train_only,
    "unconsumed_dc_dropped": _unconsumed_dropped,
    "declared_off_applied": _declared_off_applied,
    "kspace_input_never_measured": _input_never_measured,
    "delegating_step_drops_the_context": _delegating_step_drops_the_context,
}


LAW_SET = "execute/dc_application"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "declared_off_still_applies": (
        "declared_off_skips",
        "    case False{}:\n      Skip{}\n    case True{}:\n      match layer:",
        "    case False{}:\n      when(layer, Apply{Measured{}, Acquired{}}, Skip{})\n    case True{}:\n      match layer:",
    ),
    "unconsumed_dc_dropped": (
        "unconsumed_dc_refuses",
        "      match layer:\n        case False{}:\n          Refuse{}",
        "      match layer:\n        case False{}:\n          Skip{}",
    ),
    "dc_applied_only_in_training": (
        "phases_agree",
        "    case Val{}:\n      p",
        "    case Val{}:\n      Skip{}",
    ),
    "default_ones_mask": (
        "mask_is_acquired",
        "when(mk, Apply{s, Acquired{}}, Refuse{})",
        "when(mk, Apply{s, Acquired{}}, Apply{s, Substituted{}})",
    ),
    "missing_mask_skips": (
        "declared_dc_is_never_skipped",
        "when(mk, Apply{s, Acquired{}}, Refuse{})",
        "when(mk, Apply{s, Acquired{}}, Skip{})",
    ),
    "missing_measurement_skips": (
        "declared_dc_is_never_skipped",
        "          gate(mk, ModelInput{})\n        case False{}:\n          Refuse{}",
        "          gate(mk, ModelInput{})\n        case False{}:\n          Skip{}",
    ),
    "reference_read_when_unmeasured": (
        "reference_is_never_the_measurement",
        "      match kin:\n        case True{}:\n          gate(mk, ModelInput{})",
        "      match k:\n        case True{}:\n          gate(mk, Reference{})",
    ),
    "reference_read_as_measurement": (
        "measured_kspace_is_the_measurement",
        "      gate(mk, Measured{})",
        "      gate(mk, Reference{})",
    ),
    "kspace_input_dropped": (
        "kspace_input_is_the_measurement",
        "        case True{}:\n          gate(mk, ModelInput{})",
        "        case True{}:\n          Skip{}",
    ),
}
