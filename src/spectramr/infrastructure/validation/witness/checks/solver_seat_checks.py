"""Witness: every solver under ``physics.solvers`` has a seat it can fill.

It reports :func:`~spectramr.infrastructure.solver_seats.facts.judge_seats`, the judgement the model
builder raises on, and decides nothing itself.
"""

from __future__ import annotations

from spectramr.infrastructure.solver_seats.facts import judge_seats
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

__all__ = ["solver_seats_filled"]

_NAME = "solver_seats.conditions_met"
_SEVERITY = {True: Severity.ERROR, False: Severity.WARNING}


@register_witness(
    _NAME,
    category="model",
    stage=Stage.DECLARE,
    tiers=(Tier.T0, Tier.T1),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="Every solver of physics.solvers meets the conditions of its position",
    fix_hint="Each message names the solver, the position, the condition and the key to change.",
)
def solver_seats_filled(subject: WitnessSubject) -> WitnessVerdict:
    """Error on a refused seat; else the order of the steps and what is only checked at the solve."""
    judged = judge_seats(subject.settings)
    defects = [] if judged is None else judged.defects()
    refused = bool(defects)
    if judged is None:
        message = "no solver is declared under physics.solvers"
    elif defects := defects or list(judged.cautions):
        message = " | ".join(text for _, text in defects)
    else:
        order = " -> ".join(judged.order(str(subject.settings.model.model_type)))
        message = f"{order}; checked at the solve: {'; '.join(judged.checked_at_run)}"
    return WitnessVerdict(
        witness_name=_NAME,
        passed=not defects,
        message=message,
        severity=_SEVERITY[refused] if defects else Severity.INFO,
        category="model",
        stage=Stage.DECLARE,
        tier=Tier.T0,
        yaml_keys=tuple(key for key, _ in defects),
    )
