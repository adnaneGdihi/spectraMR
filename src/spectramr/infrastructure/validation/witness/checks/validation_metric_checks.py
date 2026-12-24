"""``validation_metric_names_resolve``: every checkpoint selector has a producer (T0.5).

``metrics.best_metric_name`` and ``early_stopping.metric`` name a key the
validation pass must produce. One arm once selected its checkpoint on
``val_nmse``, a key no path produced, so early stopping never fired. A selector
resolves when the runtime's own resolver (``metric_keys.resolve_metric_key``)
finds it among the keys the validation pass writes: the registry set it scores
(``validation_metric_set``), per rung and ``_mean`` when it emits rung keys only
(``validation_emits_rung_keys_only``), plus ``capabilities.emitted_metrics`` and
the universal keys. A metric that is registered but not scored, or a rung suffix
on a strategy that emits none, does not resolve.
Error when the strategy declares its emitted set or runs the default
``MetricsMixin.validation_step`` (so the written set is known); INFO census line otherwise.

``validation.scoring.compute`` is not checked here. Those names are handed to
the metrics computer verbatim, and ``check_metric_names_are_registered`` owns
them through the runtime's own predicate (#2819).
"""

from __future__ import annotations

from spectramr.core.metrics.validation_names import UNIVERSAL_VALIDATION_KEYS
from spectramr.infrastructure.services.metric_keys import resolve_metric_key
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
    "unresolved_metric_names",
    "validation_metric_names_resolve",
    "validation_owners_for",
    "validation_written_keys",
]

_NAME = "validation_metric_names_resolve"
_CATEGORY = "metrics_misconfiguration"


def unresolved_metric_names(names: list[str], emitted_keys: frozenset[str]) -> list[str]:
    """Names the runtime's own resolver (``metric_keys.resolve_metric_key``) cannot find in ``emitted_keys``."""
    return [str(n) for n in names if resolve_metric_key(str(n), emitted_keys) is None]


def _declared_names(settings) -> list[str]:
    names: list[str] = []
    metrics = getattr(settings, "metrics", None)
    best = getattr(metrics, "best_metric_name", None)
    if best:
        names.append(str(best))
    early = getattr(settings, "early_stopping", None)
    monitor = getattr(early, "metric", None)
    if monitor:
        names.append(str(monitor))
    return names


def validation_owners_for(settings) -> tuple[frozenset[str], frozenset[str], str]:
    """``(declared emitted keys, undeclared keys its validation path writes, strategy name)``.

    An unresolvable strategy keeps the ``val_loss`` exemption: which path it
    takes is unknown, and the audit already reports the strategy as
    ``"unresolved"`` rather than blaming the selector.
    """
    try:
        from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

        cls = TrainingStrategyFactory().get_strategy_class(settings)
    except Exception:
        return frozenset(), UNIVERSAL_VALIDATION_KEYS, "unresolved"
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
        universal_validation_keys,
    )

    caps = getattr(cls, "capabilities", None)
    emitted = frozenset(getattr(caps, "emitted_metrics", frozenset()) or ())
    return emitted, universal_validation_keys(cls), cls.__name__


def validation_written_keys(settings) -> tuple[frozenset[str], bool, str]:
    """``(keys validation writes, written set known?, strategy name)``.

    An unresolvable strategy keeps the universal-key exemption. The written set is known
    when the strategy declares it or runs ``MetricsMixin.validation_step`` unchanged; any
    other validation path may add keys it never declared.
    """
    declared, universal, name = validation_owners_for(settings)
    if name == "unresolved":
        return universal, False, name
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        emitted_validation_keys,
    )
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    cls = TrainingStrategyFactory().get_strategy_class(settings)
    known = bool(declared) or cls.validation_step is MetricsMixin.validation_step
    return emitted_validation_keys(settings, cls), known, name


@register_witness(
    _NAME,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="Every checkpoint selector name has an owner (registry or strategy)",
    fix_hint=(
        "Name a key the validation pass writes (a metric in metrics.compute, with its _<n>x or "
        "_mean suffix on a rung strategy), or declare it in the strategy's "
        "capabilities.emitted_metrics if its validation_step writes it."
    ),
)
def validation_metric_names_resolve(subject: WitnessSubject) -> WitnessVerdict:
    """Error (declared strategy) / advisory (undeclared) on an ownerless selector name."""
    settings = subject.settings
    names = _declared_names(settings)
    if not names:
        return WitnessVerdict(
            witness_name=_NAME,
            passed=True,
            message="no checkpoint selector declared",
            severity=Severity.INFO,
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T1,
        )
    keys, known, strategy_name = validation_written_keys(settings)
    unresolved = unresolved_metric_names(names, keys)
    if not unresolved:
        return WitnessVerdict(
            witness_name=_NAME,
            passed=True,
            message=f"all {len(names)} selector name(s) resolve (strategy {strategy_name})",
            severity=Severity.ERROR,
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T1,
        )
    if known:
        return WitnessVerdict(
            witness_name=_NAME,
            passed=False,
            message=(
                f"{len(unresolved)} name(s) are not keys the validation pass of "
                f"{strategy_name} writes: {sorted(unresolved)}. A selector no path produces means the "
                "best checkpoint is never chosen."
            ),
            severity=Severity.ERROR,
            category=_CATEGORY,
            stage=Stage.DECLARE,
            tier=Tier.T1,
            yaml_keys=(
                "metrics.best_metric_name",
                "early_stopping.metric",
            ),
        )
    return WitnessVerdict(
        witness_name=_NAME,
        passed=True,
        message=(
            f"UNVERIFIED: {sorted(unresolved)} are not keys {strategy_name} is known to write; "
            "if its validation_step writes them, declare them in emitted_metrics."
        ),
        severity=Severity.INFO,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
    )
