"""``validation.scoring.divergence_projection`` is read only by ``phase_contrast_recon``.

The projected metric family is produced by the flow-volume accumulator of that strategy.
Declared on any other strategy the knob would be read by nothing, so the arm is refused at
audit time rather than reporting a family that is silently absent (non-negotiable 8).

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

__all__ = ["KNOB", "divergence_projection_needs_phase_contrast_recon"]

_CATEGORY = "dead_knob"
_NAME = "divergence_projection_needs_phase_contrast_recon"
KNOB = "validation.scoring.divergence_projection"
_STRATEGY = "phase_contrast_recon"
_FIX = f"Drop {KNOB}, or declare training.training_mode: {_STRATEGY}."


def _strategy_class(settings: object) -> tuple[type | None, str | None]:
    """``(class, None)``, or ``(None, the factory's refusal)``; any other error propagates."""
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    try:
        return TrainingStrategyFactory().get_strategy_class(settings), None
    except ConfigurationError as exc:
        return None, str(exc)


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="validation.scoring.divergence_projection is declared only on phase_contrast_recon",
    fix_hint=_FIX,
)
def divergence_projection_needs_phase_contrast_recon(subject: WitnessSubject) -> WitnessVerdict:
    """Error when the projected family is declared where no strategy produces it."""
    from spectramr.infrastructure.training.strategies.phase_contrast_recon_strategy import (
        PhaseContrastReconStrategy,
    )

    settings = subject.settings
    scoring = getattr(getattr(settings, "validation", None), "scoring", None)
    declared = getattr(scoring, "divergence_projection", None) is not None
    resolved, refusal = _strategy_class(settings) if declared else (None, None)
    if not declared or (resolved is not None and issubclass(resolved, PhaseContrastReconStrategy)):
        return WitnessVerdict(
            witness_name=_NAME,
            passed=True,
            message=f"{KNOB} is absent or read by {_STRATEGY}",
            severity=Severity.INFO,
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T1,
        )
    if refusal is not None:
        message = f"{KNOB} is declared but the arm's strategy does not resolve: {refusal}"
    else:
        message = (
            f"{KNOB} is declared, but only {_STRATEGY} scores velocity volumes; this arm's "
            "strategy would never publish the `_div_projected` metrics."
        )
    return WitnessVerdict(
        witness_name=_NAME,
        passed=False,
        message=message,
        severity=Severity.ERROR,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=(KNOB, "training.training_mode"),
        fix_hint=_FIX,
    )
