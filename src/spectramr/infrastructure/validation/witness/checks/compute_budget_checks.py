"""SPEC-LIFECYCLE-001 X8: the witness ``declared_compute_budget_fits``.

Evaluates the strategy's declared :class:`~spectramr.core.memory_budget_declared.ComputeBudget`
against the arm's declared shapes: an analytic lower bound of one step's activation memory above
the declared peak (itself capped at 16 GB) is a defect. An arm whose shapes are not declared is
reported as not evaluated, in the message, never as fitting. Cost class: T0, host-side arithmetic,
once per audit; nothing is allocated.
"""

from __future__ import annotations

from spectramr.core.memory_budget_declared import estimate_for_config
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategy_factory import declared_strategy_class
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Subject,
    Tier,
    WitnessVerdict,
    register_witness,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject
from spectramr.models.capabilities import StrategyCapabilities

WITNESS_NAME = "declared_compute_budget_fits"


def _verdict(passed: bool, message: str, *, hint: str | None = None, info: bool = False):
    return WitnessVerdict(
        witness_name=WITNESS_NAME,
        passed=passed,
        message=message,
        severity=Severity.INFO if info else Severity.ERROR,
        category="compute_budget",
        stage=Stage.DECLARE,
        tier=Tier.T0,
        fix_hint=hint,
    )


@register_witness(
    WITNESS_NAME,
    category="compute_budget",
    stage=Stage.DECLARE,
    tiers=(Tier.T0,),
    subjects=(Subject.NONE,),
    class_ids=("X8",),
    fix_hint="Shrink data.loader.batch_size or data.sampling.patch_size, or the strategy's graphs.",
)
def declared_compute_budget_fits(subject: WitnessSubject) -> WitnessVerdict:
    """The arm's step memory lower bound fits the strategy's declared peak (at most 16 GB)."""
    try:
        cls = declared_strategy_class(subject.raw_config)
    except ConfigurationError:
        return _verdict(
            True, "strategy does not resolve; the strategy checks report it.", info=True
        )
    caps = getattr(cls, "capabilities", None)
    if not isinstance(caps, StrategyCapabilities):
        return _verdict(True, "no strategy capabilities declared; budget not evaluated.", info=True)
    budget = caps.compute_budget
    bound, why = estimate_for_config(budget, subject.raw_config)
    if bound is None:
        return _verdict(True, f"budget not evaluated: {why}.", info=True)
    if bound > budget.peak_memory_gb:
        return _verdict(
            False,
            f"{cls.__name__} needs at least {bound:.2f} GB per step ({why}), over its declared "
            f"{budget.peak_memory_gb:g} GB budget.",
            hint="Shrink data.loader.batch_size or data.sampling.patch_size.",
        )
    return _verdict(
        True, f"lower bound {bound:.3f} GB within {budget.peak_memory_gb:g} GB ({why})."
    )
