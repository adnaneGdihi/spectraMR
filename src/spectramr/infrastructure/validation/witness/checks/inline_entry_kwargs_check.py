"""A list entry's ``kwargs`` must reach the loss it names, checked from the class declarations alone.

``reject_kwargs_ignored_by_inline_strategy`` refuses such kwargs when the loss builder runs, which
only ``audit --probe`` reaches. This witness applies the same rule in plain ``audit``, so the one
rule keeps one owner and a dropped knob is caught before any build.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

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

__all__ = ["entry_kwargs_defects", "inline_entry_kwargs_are_routed"]

_NAME = "inline_entry_kwargs_are_routed"
_LISTS = ("image_losses", "kspace_losses", "complex_losses", "latent_losses")


def entry_kwargs_defects(settings: object, strategy_cls: type | None) -> list[str]:
    """One message per enabled entry whose kwargs the strategy computes inline and would drop."""
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.inline_entry_kwargs import (
        reject_kwargs_ignored_by_inline_strategy,
    )

    if strategy_cls is None:
        return []
    losses = getattr(settings, "losses", None)
    out: list[str] = []
    for list_name in _LISTS:
        for entry in getattr(losses, list_name, None) or []:
            kwargs = getattr(entry, "kwargs", None)
            if not kwargs or not getattr(entry, "enabled", True):
                continue
            try:
                reject_kwargs_ignored_by_inline_strategy(
                    strategy_cls, entry.name, kwargs, settings
                )
            except ConfigurationError as exc:
                out.append(f"losses.{list_name}: {exc}")
    return out


@register_witness(
    _NAME,
    category="dead_knob",
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="A loss entry's kwargs are not dropped by a strategy that computes the loss inline",
    fix_hint=(
        "Remove the kwargs from the entry, or route the term through build_listed_losses and "
        "declare it in the strategy's routed_loss_kwargs."
    ),
)
def inline_entry_kwargs_are_routed(subject: WitnessSubject) -> WitnessVerdict:
    """Error on an entry whose kwargs an inline-computing strategy would silently drop."""
    settings = subject.settings
    defects = entry_kwargs_defects(settings, _resolve_strategy(settings))
    return WitnessVerdict(
        witness_name=_NAME,
        passed=not defects,
        message="; ".join(defects) if defects else "no loss entry kwargs are dropped",
        severity=Severity.ERROR if defects else Severity.INFO,
        category="dead_knob",
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=tuple(f"losses.{n}" for n in _LISTS) if defects else (),
    )
