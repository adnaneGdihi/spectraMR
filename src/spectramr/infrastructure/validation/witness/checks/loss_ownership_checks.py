"""Every declared ``losses.image_losses`` entry reaches the objective (mrixfields review 2026-09-03).

A strategy declares its loss ownership on the class: ``inline_losses`` (the
names it computes itself) and ``folds_image_losses`` (whether the other
declared entries reach the objective through the parent's builder path or the
fold). A declared name that is neither inline nor folded-and-registered is
dropped at runtime without a trace; on the mrixfields cohort 26 arms declared
an ``l1`` on score-matching and velocity strategies that never computed one,
and the audit's loss census read it as the objective. The rule lives in
``loss_folding.unreachable_image_losses``. A strategy that has not declared its
ownership is unverified, and unverified is never a pass: a WARNING for the
strategies on :data:`UNDECLARED_OWNERSHIP_BASELINE`, an ERROR for any other.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

from spectramr.infrastructure.validation.witness.checks.loss_ownership_baseline import (
    UNDECLARED_OWNERSHIP_BASELINE,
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

__all__ = [
    "UNDECLARED_OWNERSHIP_BASELINE",
    "declared_image_loss_names",
    "declared_list_entries",
    "domain_losses_reach_the_objective",
    "image_losses_reach_the_objective",
    "loss_ownership_defect",
    "ownership_outcome",
]

_CATEGORY = "dead_knob"
_NAME = "image_losses_reach_the_objective"
KEY = "losses.image_losses"


def ownership_outcome(lost: bool, unverified: bool, legacy: bool) -> Severity | None:
    """The witness severity, or None for a pass: lost fails, unverified never passes."""
    if lost:
        return Severity.ERROR
    if unverified:
        return Severity.WARNING if legacy else Severity.ERROR
    return None


def _on_baseline(strategy_cls: type | None) -> bool:
    return strategy_cls is not None and strategy_cls.__name__ in UNDECLARED_OWNERSHIP_BASELINE


def declared_list_entries(settings: object, list_name: str) -> list[str]:
    """The ``losses.<list_name>`` names, raw as written, whose declared weight is nonzero.

    The weight is the weight table's (``build_loss_weight_table``), the one owner the
    objective reads, so an entry the table weighs at zero is declared off, not dropped.
    """
    from spectramr.models.losses.weights import build_loss_weight_table, canonical_loss_name

    losses = getattr(settings, "losses", None)
    entries = getattr(losses, list_name, None) or []
    table = build_loss_weight_table(losses)
    out: list[str] = []
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else getattr(entry, "name", None)
        spec = table.get(canonical_loss_name(str(name))) if name else None
        if spec is not None and spec.enabled and spec.weight > 0:
            out.append(str(name))
    return out


def declared_image_loss_names(settings: object) -> list[str]:
    """The active ``losses.image_losses`` names, raw as written."""
    return declared_list_entries(settings, "image_losses")


def loss_ownership_defect(
    names: list[str], strategy_cls: type | None, settings: object = None
) -> tuple[str | None, bool]:
    """``(message, declared)``: the finding or None, and whether the strategy declared.

    ``declared`` False means the strategy has not stated its ownership, which the
    caller reports as UNVERIFIED rather than as a pass.
    """
    from spectramr.infrastructure.training.strategies.loss_folding import (
        inline_losses_for,
        list_folding,
        unreachable_image_losses,
    )
    from spectramr.models.losses.computers.unified_diffusion_reconstruction import (
        ADVERSARIAL_REGULARIZATION_LOSSES,
    )
    from spectramr.models.losses.registry import LossRegistry

    if strategy_cls is None:
        return None, False
    inline = inline_losses_for(strategy_cls, settings)
    folds = list_folding(strategy_cls)["image_losses"]
    if inline is None or folds is None:
        return None, False

    def _reaches_when_folded(name: str) -> bool:
        if name.lower() in ADVERSARIAL_REGULARIZATION_LOSSES:
            return False  # built, then skipped by the unified computer
        return LossRegistry.is_selectable(name)

    lost = unreachable_image_losses(names, inline, folds, _reaches_when_folded)
    if not lost:
        return None, True
    route = "folds the builder's registered entries" if folds else "folds nothing"
    return (
        f"{KEY} declares {lost} but {strategy_cls.__name__} computes inline only "
        f"{sorted(inline) or 'nothing'} and {route}: the entry is dropped at runtime and the "
        "audit's loss census reads it as the objective."
    ), True


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="Every declared image loss is computed inline or folded by the strategy",
    fix_hint=(
        "Delete the entry, declare the name the strategy computes inline, or move the arm "
        "onto a strategy that folds the builder's losses (inline_losses / folds_image_losses "
        "on the strategy class say which)."
    ),
)
def image_losses_reach_the_objective(subject: WitnessSubject) -> WitnessVerdict:
    """Error on a declared entry no route computes; UNVERIFIED on an undeclared strategy."""
    settings = subject.settings
    names = declared_image_loss_names(settings)
    if not names:
        return WitnessVerdict(
            witness_name=_NAME,
            passed=True,
            message="no image losses declared",
            severity=Severity.INFO,
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T1,
        )
    strategy_cls = _resolve_strategy(settings)
    message, declared = loss_ownership_defect(names, strategy_cls, settings)
    if not declared:
        who = strategy_cls.__name__ if strategy_cls is not None else "an unresolved strategy"
        return WitnessVerdict(
            witness_name=_NAME,
            passed=False,
            message=(
                f"UNVERIFIED: {who} has not declared inline_losses and folds_image_losses "
                f"(or folded_loss_lists), so whether {names} reach the objective is not "
                "known, and unknown is not a pass"
            ),
            severity=ownership_outcome(False, True, _on_baseline(strategy_cls)),
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T1,
            yaml_keys=(KEY,),
        )
    if message is None:
        return WitnessVerdict(
            witness_name=_NAME,
            passed=True,
            message=f"all {len(names)} declared image loss(es) reach {strategy_cls.__name__}'s objective",
            severity=Severity.INFO,
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T1,
        )
    return WitnessVerdict(
        witness_name=_NAME,
        passed=False,
        message=message,
        severity=Severity.ERROR,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=(KEY,),
    )


_DOMAIN_NAME = "domain_losses_reach_the_objective"
_DOMAIN_LISTS = ("kspace_losses", "complex_losses", "latent_losses")


def _domain_verdict(passed: bool, message: str, severity: Severity) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=_DOMAIN_NAME,
        passed=passed,
        message=message,
        severity=severity,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=tuple(f"losses.{n}" for n in _DOMAIN_LISTS) if not passed else (),
    )


@register_witness(
    _DOMAIN_NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="Every declared k-space, complex and latent loss reaches the strategy's objective",
    fix_hint=(
        "Delete the entry, or move the arm onto a strategy whose folded_loss_lists names the "
        "list (or whose inline_losses names the term)."
    ),
)
def domain_losses_reach_the_objective(subject: WitnessSubject) -> WitnessVerdict:
    """Error on a built entry the strategy drops; UNVERIFIED where folding is undeclared."""
    from spectramr.infrastructure.training.strategies.loss_folding import (
        inline_losses_for,
        list_folding,
        unreachable_losses,
    )

    settings = subject.settings
    entries = [(n, raw) for n in _DOMAIN_LISTS for raw in declared_list_entries(settings, n)]
    if not entries:
        return _domain_verdict(True, "no k-space, complex or latent losses declared", Severity.INFO)
    strategy_cls = _resolve_strategy(settings)
    if strategy_cls is None:
        return _domain_verdict(
            False,
            "UNVERIFIED: the strategy did not resolve, so whether the declared domain "
            "losses reach the objective is not known, and unknown is not a pass",
            Severity.ERROR,
        )
    inline = inline_losses_for(strategy_cls, settings) or frozenset()
    from spectramr.models.losses.registry import LossRegistry

    lost, unverified = unreachable_losses(
        entries, inline, list_folding(strategy_cls), LossRegistry.is_selectable
    )
    who = strategy_cls.__name__
    severity = ownership_outcome(bool(lost), bool(unverified), _on_baseline(strategy_cls))
    if lost:
        named = ", ".join(f"losses.{lst}: {raw}" for lst, raw in lost)
        return _domain_verdict(
            False,
            f"{named} is built but {who} does not add it to the objective: the term is "
            "dropped at runtime while the audit's loss census reads it as trained.",
            Severity.ERROR,
        )
    if severity is not None:
        named = ", ".join(f"{lst}: {raw}" for lst, raw in unverified)
        return _domain_verdict(
            False,
            f"UNVERIFIED: {who} has not declared folded_loss_lists, so whether {named} "
            "reach the objective is not known, and unknown is not a pass",
            severity,
        )
    return _domain_verdict(
        True, f"all {len(entries)} declared domain loss(es) reach {who}'s objective", Severity.INFO
    )
