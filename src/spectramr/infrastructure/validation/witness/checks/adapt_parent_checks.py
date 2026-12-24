"""SPEC-LIFECYCLE-001 X4: an ADAPT-stage arm declares the checkpoint it adapts.

An adapt strategy continues from weights another stage produced, so an arm that names no parent
adapts a randomly initialised network. Required by every strategy declared ``LifecycleStage.ADAPT``.
Cost class: T0, host-side, once per audit; no model, no device.
"""

from __future__ import annotations

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["adapt_stage_declares_parent"]

_NAME = "adapt_stage_declares_parent"
_FIX = (
    "Set model.checkpoint_path to the parent checkpoint (standalone arm), or give the campaign "
    "arm a checkpoint_from naming the stage and experiment that trains it."
)


@register_witness(
    _NAME,
    category="lifecycle",
    stage=Stage.DECLARE,
    tiers=(Tier.T0,),
    subjects=(Subject.CONFIG,),
    class_ids=("X4",),
    description="an adapt-stage arm names the checkpoint it adapts",
    fix_hint=_FIX,
)
def adapt_stage_declares_parent(subject: WitnessSubject) -> list[WitnessVerdict]:
    """A failing verdict for an adapt-stage arm with no parent; nothing for any other arm."""
    from spectramr.infrastructure.training.lifecycle_stage import (
        declares_parent,
        lifecycle_stage_of,
    )

    try:
        stage = lifecycle_stage_of(subject.raw_config)
    except ConfigurationError:
        return []
    if stage is not LifecycleStage.ADAPT or declares_parent(subject.raw_config):
        return []
    return [
        WitnessVerdict(
            witness_name=_NAME,
            passed=False,
            message="An adapt-stage arm declares no parent checkpoint: model.checkpoint_path is unset.",
            severity=Severity.ERROR,
            category="lifecycle",
            stage=Stage.DECLARE,
            tier=Tier.T0,
            yaml_keys=("model.checkpoint_path",),
            fix_hint=_FIX,
        )
    ]
