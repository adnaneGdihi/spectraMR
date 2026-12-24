"""``validation.scoring.test_time_optimization`` needs a model that declares the maps it refines.

The objective's ``required_keys`` must be a subset of the model class's ``TISSUE_PARAM_KEYS``;
declared on a model with none, the estimator would raise on the first validation batch, so the arm
is refused at audit time. This witness is the one owner of "this model can carry this objective".

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["KNOB", "tto_objective_needs_declared_maps"]

_CATEGORY = "dead_knob"
_NAME = "tto_objective_needs_declared_maps"
KNOB = "validation.scoring.test_time_optimization"
_FIX = f"Drop {KNOB}, or use a model that declares TISSUE_PARAM_KEYS (bloch_parameter_bottleneck)."


def _verdict(passed: bool, message: str) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=_NAME,
        passed=passed,
        message=message,
        severity=Severity.INFO if passed else Severity.ERROR,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=() if passed else (KNOB, "model.model_type"),
        fix_hint=None if passed else _FIX,
    )


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="a test-time objective's required maps are declared by the arm's model class",
    fix_hint=_FIX,
)
def tto_objective_needs_declared_maps(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the declared objective needs maps the model class does not declare."""
    from spectramr.infrastructure.optimization.tto.objectives import TTO_OBJECTIVES
    from spectramr.models.registry import get_model_class

    settings = subject.settings
    knob = getattr(
        getattr(getattr(settings, "validation", None), "scoring", None),
        "test_time_optimization",
        None,
    )
    if knob is None:
        return _verdict(True, f"{KNOB} is not declared")
    model_type = settings.model.model_type
    needs = TTO_OBJECTIVES[knob.objective].required_keys
    declared = getattr(get_model_class(model_type), "TISSUE_PARAM_KEYS", None)
    if declared is None:
        return _verdict(
            False,
            f"{KNOB} needs a model that declares the maps it refines; {model_type} declares "
            "no TISSUE_PARAM_KEYS.",
        )
    if not set(needs) <= set(declared):
        return _verdict(
            False,
            f"{knob.objective} needs {tuple(needs)}; {model_type} declares {tuple(declared)}.",
        )
    return _verdict(True, f"{knob.objective} needs {tuple(needs)}, declared by {model_type}")
