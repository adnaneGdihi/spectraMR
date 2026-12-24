"""``physics.digital_twin`` degradation keys must name an axis the twin can apply (DECLARE, T1).

The legal names depend on the simulator's native axes and ``DEGRADATION_REGISTRY``,
so the config schema cannot check them without importing infrastructure. This
witness calls the one owner, ``twin_levels.validate_degradation_knobs``, so a typo
such as ``b_0`` fails ``spectramr audit`` instead of the strategy setup that builds
the twin. It runs whether or not the twin is enabled, as the schema check it
replaces did.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from spectramr.infrastructure.physics.twin_levels import validate_degradation_knobs
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["twin_degradation_knobs_known"]

_CATEGORY = "dead_knob"
_NAME = "twin_degradation_knobs_known"
_CLASS_IDS = ("dead_knob.twin_degradation_axes",)
_KEYS = tuple(
    f"physics.digital_twin.{k}"
    for k in (
        "progressive_degradations",
        "degradation_ranges",
        "degradation_schedules",
        "severity_axes",
    )
)


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=_CLASS_IDS,
    severity=Severity.ERROR,
    description="Every digital-twin degradation key names an axis the twin applies",
    fix_hint=(
        "Correct the axis name to a native twin axis or a DEGRADATION_REGISTRY key, and "
        "list a severity_axes entry in progressive_degradations."
    ),
)
def twin_degradation_knobs_known(subject: WitnessSubject) -> WitnessVerdict:
    """Error with the owner's message on an unknown or unapplied axis; INFO pass otherwise."""
    physics = subject.settings.physics
    if physics is None:
        return _verdict(None, "no physics block, so no digital-twin degradation keys")
    twin = physics.digital_twin
    try:
        validate_degradation_knobs(
            progressive_degradations=twin.progressive_degradations,
            degradation_ranges=twin.degradation_ranges,
            degradation_schedules=twin.degradation_schedules,
            severity_axes=twin.severity_axes,
        )
    except ValueError as exc:
        return _verdict(str(exc), "")
    return _verdict(None, "every digital-twin degradation key names an applied axis")


def _verdict(defect: str | None, message: str) -> WitnessVerdict:
    passed = defect is None
    return WitnessVerdict(
        witness_name=_NAME,
        passed=passed,
        message=message if defect is None else defect,
        severity=Severity.INFO if passed else Severity.ERROR,
        category=_CATEGORY,
        class_ids=_CLASS_IDS,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=() if passed else _KEYS,
    )
