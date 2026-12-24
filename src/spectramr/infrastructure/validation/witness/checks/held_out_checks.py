"""Declared held-out validation levels have an operator in the resolved strategy.

The question is the one ``BaseTrainingStrategy.__init__`` refuses on, asked
before a model exists: both call ``held_out_blocker``, so the witness and the
refusal cannot disagree. An arm with the gate off declares no levels and passes.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from spectramr.infrastructure.training.utils.held_out_severity import (
    declared_held_out_levels,
    declared_validation_twin,
    held_out_acceleration_points,
    held_out_blocker,
    held_out_severity_points,
)
from spectramr.infrastructure.validation.witness.checks.declared_readout import (
    declared_readout_verdict,
    reader_defect,
)
from spectramr.infrastructure.validation.witness.checks.undersampling_checks import (
    _resolve_strategy,
)
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["held_out_levels_have_a_reader"]

_CATEGORY = "dead_knob"
_NAME = "held_out_levels_have_a_reader"
# No failure-class taxonomy is published in-tree; the id names the category and the knob.
_CLASS_IDS = ("dead_knob.held_out_levels",)


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=_CLASS_IDS,
    severity=Severity.ERROR,
    description="Declared held-out validation levels have an operator in the resolved strategy",
    fix_hint=(
        "Remove the held-out grid, or move the arm onto a strategy whose "
        "held_out_level_blocker serves that kind (the reason names what is missing)."
    ),
)
def held_out_levels_have_a_reader(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the resolved strategy refuses a declared level; pass (INFO) otherwise."""
    settings = subject.settings
    if not (
        held_out_severity_points(settings)
        or held_out_acceleration_points(settings)
        or declared_validation_twin(settings) is not None
    ):
        return declared_readout_verdict(
            _NAME,
            category=_CATEGORY,
            class_ids=_CLASS_IDS,
            defect=None,
            message="no held-out validation levels declared",
        )
    strategy_cls = _resolve_strategy(settings)
    defect = reader_defect(strategy_cls, lambda cls: held_out_blocker(cls, settings))
    if strategy_cls is None:
        return declared_readout_verdict(
            _NAME,
            category=_CATEGORY,
            class_ids=_CLASS_IDS,
            defect=f"held-out levels are declared but {defect}",
            message="",
        )
    declared = declared_held_out_levels(strategy_cls, settings)
    served = ", ".join(f"{kind} {list(levels)}" for kind, (_key, levels) in declared.items())
    return declared_readout_verdict(
        _NAME,
        category=_CATEGORY,
        class_ids=_CLASS_IDS,
        defect=defect,
        message=f"{strategy_cls.__name__} serves the declared held-out levels ({served})",
        yaml_keys=tuple(key for key, _levels in declared.values()),
    )
