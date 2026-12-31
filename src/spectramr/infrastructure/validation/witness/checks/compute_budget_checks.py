"""SPEC-LIFECYCLE-001 X8: the witness ``declared_compute_budget_fits``.

Compares an analytic lower bound of one step's activation memory, from the arm's declared shapes
and the strategy's :class:`~spectramr.core.memory_budget_declared.ComputeBudget`, against
``optimization.memory.peak_budget_gb``. An arm that sets no budget, or declares no shapes, is
reported as not evaluated, never as fitting. Cost class: T0, host-side arithmetic, once per audit.
"""

from __future__ import annotations

from spectramr.core.memory_budget_declared import estimate_for_config, lookup_dotted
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
_FIX_HINT = "Shrink data.loader.batch_size or data.sampling.patch_size, or raise the budget."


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
    fix_hint=_FIX_HINT,
)
def declared_compute_budget_fits(subject: WitnessSubject) -> WitnessVerdict:
    """The arm's step memory lower bound fits the budget its config sets."""
    declared_gb = lookup_dotted(subject.raw_config, "optimization.memory.peak_budget_gb")
    if declared_gb is None:
        return _verdict(
            True, "budget not evaluated: optimization.memory.peak_budget_gb is unset.", info=True
        )
    try:
        cls = declared_strategy_class(subject.raw_config)
    except ConfigurationError:
        return _verdict(
            True, "strategy does not resolve; the strategy checks report it.", info=True
        )
    caps = getattr(cls, "capabilities", None)
    if not isinstance(caps, StrategyCapabilities):
        return _verdict(True, "no strategy capabilities declared; budget not evaluated.", info=True)
    bound, why = estimate_for_config(caps.compute_budget, subject.raw_config)
    if bound is None:
        return _verdict(True, f"budget not evaluated: {why}.", info=True)
    if bound > declared_gb:
        return _verdict(
            False,
            f"{cls.__name__} needs at least {bound:.2f} GB per step ({why}), over "
            f"optimization.memory.peak_budget_gb={declared_gb:g}.",
            hint=_FIX_HINT,
        )
    return _verdict(True, f"lower bound {bound:.3f} GB within {declared_gb:g} GB ({why}).")
