"""Every loss the strategy trains on is declared by the arm.

The rule is ``strategies/required_losses.py``, which ``LossBuilder.validate`` applies to a run.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from spectramr.domain.exceptions import ConfigurationError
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

__all__ = ["required_losses_are_declared"]

_NAME = "required_losses_are_declared"
_CATEGORY = "undeclared_objective"


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="The arm declares every loss its strategy trains on",
    fix_hint="Add the named entry under losses:, at weight 0 to turn the term off.",
)
def required_losses_are_declared(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the strategy would train on a loss the arm does not name."""
    from spectramr.infrastructure.training.strategies.required_losses import (
        refuse_missing_required_losses,
        required_losses_for,
    )

    settings = subject.settings
    strategy_cls = _resolve_strategy(settings)
    message, passed = "the strategy requires no loss of its own", True
    keys: tuple[str, ...] = ()
    if strategy_cls is not None and (required := required_losses_for(strategy_cls, settings)):
        message = f"{sorted(required)} declared"
        try:
            refuse_missing_required_losses(strategy_cls, settings)
        except ConfigurationError as exc:
            message, passed = str(exc), False
            keys = tuple(sorted({f"losses.{where}" for where in required.values()}))
    return WitnessVerdict(
        witness_name=_NAME,
        passed=passed,
        message=message,
        severity=Severity.INFO if passed else Severity.ERROR,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=keys,
    )
