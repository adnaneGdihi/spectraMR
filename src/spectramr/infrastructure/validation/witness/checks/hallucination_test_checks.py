"""An enabled ``validation.gates.hallucination_test`` is computed by the resolved strategy.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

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

__all__ = ["hallucination_test_has_a_reader"]

_CATEGORY = "dead_knob"
_NAME = "hallucination_test_has_a_reader"
_CLASS_IDS = ("dead_knob.hallucination_test",)
_KEY = "validation.gates.hallucination_test"


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    class_ids=_CLASS_IDS,
    severity=Severity.ERROR,
    description="An enabled hallucination test is computed by the resolved strategy",
    fix_hint=f"Remove {_KEY}; only diffusion validation with an acceleration cascade computes it.",
)
def hallucination_test_has_a_reader(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the resolved strategy never computes the enabled test; pass (INFO) otherwise."""
    settings = subject.settings
    gates = settings.validation.gates if settings.validation is not None else None
    if gates is None or not gates.hallucination_test.enabled:
        return declared_readout_verdict(
            _NAME,
            category=_CATEGORY,
            class_ids=_CLASS_IDS,
            defect=None,
            message="the hallucination test is off",
        )
    defect = reader_defect(
        _resolve_strategy(settings), lambda cls: cls.hallucination_test_blocker(settings)
    )
    return declared_readout_verdict(
        _NAME,
        category=_CATEGORY,
        class_ids=_CLASS_IDS,
        defect=f"{_KEY} is enabled, but {defect}" if defect else None,
        message="the resolved strategy computes the hallucination test",
        yaml_keys=(_KEY,),
    )
