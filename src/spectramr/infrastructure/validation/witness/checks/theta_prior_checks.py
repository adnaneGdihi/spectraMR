"""``physics.digital_twin.theta_prior`` must be applicable to the twin it multiplies (DECLARE, T1).

Calls the one owner, ``theta_prior.theta_prior_defects``: an axis the configured twin does not
read, a bound past the axis' severity law, an axis another twin key already drives, and a
declared regime whose analytic mass is below ``min_regime_mass`` (epoch 0 of a ramp included).
Cost class: T0, config only. Registration is by import (the witness package walk).
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.infrastructure.physics.digital_twin.theta_prior import theta_prior_defects
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["WITNESS_NAME", "check_theta_prior", "theta_prior_declared"]

WITNESS_NAME = "theta_prior_declared"
_CATEGORY = "dead_knob"
_CLASS_IDS = ("dead_knob.theta_prior",)
_KEY = "physics.digital_twin.theta_prior"


def _verdict(defect: str | None) -> WitnessVerdict:
    passed = defect is None
    return WitnessVerdict(
        witness_name=WITNESS_NAME,
        passed=passed,
        message="the declared theta prior (if any) is applicable to the twin" if passed else defect,
        severity=Severity.INFO if passed else Severity.ERROR,
        category=_CATEGORY,
        class_ids=_CLASS_IDS,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=() if passed else (_KEY,),
    )


def check_theta_prior(config: dict[str, Any]) -> list[WitnessVerdict]:
    """Failing verdicts for the prior of a raw config dict; an empty list is clean or no prior."""
    twin = (config.get("physics") or {}).get("digital_twin") or {}
    if not twin.get("theta_prior"):
        return []
    try:
        dt = DigitalTwinConfig.model_validate(twin)
    except ValueError as exc:
        return [_verdict(f"{_KEY} does not validate: {exc}")]
    return [_verdict(defect) for defect in theta_prior_defects(dt)]


@register_witness(
    WITNESS_NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=_CLASS_IDS,
    severity=Severity.ERROR,
    description="A declared theta prior names axes the twin reads, within their laws, with "
    "every regime's analytic mass above min_regime_mass",
    fix_hint="Enable the axis on the twin, lower the bound, drop the duplicate twin key, or "
    "widen the starved regime (or lower min_regime_mass).",
)
def theta_prior_declared(subject: WitnessSubject) -> WitnessVerdict:
    """One verdict naming every defect of the declared prior; an INFO pass without any."""
    physics = subject.settings.physics
    defects = [] if physics is None else theta_prior_defects(physics.digital_twin)
    return _verdict("; ".join(defects) if defects else None)
