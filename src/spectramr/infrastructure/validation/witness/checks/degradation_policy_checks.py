"""The ranges a degradation policy acts in lie inside what each degradation can apply.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.witness.checks.declared_readout import (
    declared_readout_verdict,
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

__all__ = ["degradation_policy_ranges_are_physical", "range_defect"]

_CATEGORY = "dead_knob"
_NAME = "degradation_policy_ranges_are_physical"
_CLASS_IDS = ("dead_knob.degradation_policy_ranges",)
_KEYS = (
    "training.degradation_policy.severity_axes",
    "training.quality_matching.picker.severity_axes",
)


def range_defect(settings: Any) -> str | None:
    """What is wrong with a declared range, by axis; None when each one can be applied."""
    from spectramr.infrastructure.physics.severity_local import LocalSeverity

    training = settings.training
    picker = getattr(getattr(training, "quality_matching", None), "picker", None)
    owners = (getattr(training, "degradation_policy", None), picker)
    found = []
    for key, owner in zip(_KEYS, owners, strict=True):
        for name, axis in (getattr(owner, "severity_axes", None) or {}).items():
            try:
                LocalSeverity.resolve(name, axis)
            except (KeyError, ValueError) as exc:
                found.append(f"{key}.{name}: {exc}")
    return "; ".join(found) or None


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=_CLASS_IDS,
    severity=Severity.ERROR,
    description="Each range of a degradation policy lies in what the degradation can apply",
    fix_hint="Keep start and end inside the valid range and the declared direction of the axis.",
)
def degradation_policy_ranges_are_physical(subject: WitnessSubject) -> WitnessVerdict:
    """Error on a range the degradation cannot apply."""
    return declared_readout_verdict(
        _NAME,
        category=_CATEGORY,
        class_ids=_CLASS_IDS,
        defect=range_defect(subject.settings),
        message="every range of the degradation policy can be applied, or none is declared",
        yaml_keys=_KEYS,
    )
