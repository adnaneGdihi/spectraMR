"""Is what the arm declares the set its validation pass actually scores?

``metrics.compute`` selects the training metrics (``train_*``) and, when
``validation.scoring.compute`` is absent, the validation and test metrics too. When
``validation.scoring.compute`` is set it alone selects what validation and test score,
so it must contain every ``metrics.compute`` entry: a name it omits is measured on
training batches only, which no reader of ``metrics.compute`` expects.

That case is an error for the k-space filling cohort only
(``is_kspace_filling_cohort``; owner decision on #4090, 2026-11-22), and only
when the arm lists ``metrics.compute`` explicitly and its ``validation_step`` reaches
the metrics computer; the cohort is also refused ``kspace_error``. Every other arm,
the ``compute_*`` flag path and the reverse direction (scored but not declared) stay
an INFO census, as do the selectors that name an unscored key. The scored set comes from
``validation_metric_set``, the function the metrics computer itself is built from.

Registration is by import (the witness package walk).
"""

from __future__ import annotations

import inspect
import re
from types import SimpleNamespace

from spectramr.infrastructure.services.metric_keys import resolve_metric_key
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
    "metric_surface_gap",
    "metrics_compute_is_scored",
    "selectors_name_scored_keys",
    "validation_uses_metrics_computer",
]

_CATEGORY = "metrics_misconfiguration"
_SCORED = "metrics_compute_is_scored_at_validation"
_SELECTORS = "validation_selectors_name_scored_keys"


def _info(name: str, message: str) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=name,
        passed=True,
        message=message,
        severity=Severity.INFO,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
    )


#: Calls through which a ``validation_step`` reaches the metrics computer.
_COMPUTER_MARKERS = re.compile(
    r"validation_metrics_computer|_score_validation_output|super\([^)]*\)\.validation_step"
)
_SELF_CALL = re.compile(r"self\.(\w+)\(")
#: How many ``self.<method>(...)`` hops to follow from ``validation_step``.
_DEPTH = 4


def validation_uses_metrics_computer(strategy_cls: type) -> bool:
    """Whether the ``validation_step`` that runs for ``strategy_cls`` reaches the computer.

    An override that writes its own keys never scores the registry set, however
    ``validation.scoring.compute`` reads; counting that set as scored is how this
    census once called arms clean that select on a key nothing writes. The resolved
    method's source is searched, following ``self.<method>(...)`` calls a few hops
    deep, because overrides (diffusion's among them) reach the computer through
    helpers. Indirection beyond that reads as not reaching it, so the census errs
    towards reporting a gap.
    """
    seen: set[str] = set()
    frontier = ["validation_step"]
    for _ in range(_DEPTH):
        nxt: list[str] = []
        for name in frontier:
            if name in seen:
                continue
            seen.add(name)
            fn = getattr(strategy_cls, name, None)
            try:
                src = inspect.getsource(fn)
            except (OSError, TypeError):
                continue
            if _COMPUTER_MARKERS.search(src):
                return True
            nxt.extend(_SELF_CALL.findall(src))
        frontier = nxt
    return False


def _scored(settings, strategy_cls) -> tuple[set[str], frozenset[str], str] | None:
    """``(registry keys validation writes, owned keys, source)``."""
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
        universal_validation_keys,
    )
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        validation_metric_set,
    )

    chosen = validation_metric_set(settings, strategy_cls)
    owned = chosen.emitted | universal_validation_keys(strategy_cls)
    registry = set(chosen.registry) if validation_uses_metrics_computer(strategy_cls) else set()
    return registry, owned, chosen.source


def metric_surface_gap(settings, strategy_cls) -> tuple[list[str], list[str], str] | None:
    """``(declared but unscored, scored but undeclared, source)`` for one arm."""
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin

    metrics = settings.metrics
    scored = _scored(settings, strategy_cls)
    if not metrics or scored is None:
        return None
    declared = MetricsMixin._extract_metrics_from_config(SimpleNamespace(), metrics)
    registry, owned, source = scored
    missing = [m for m in declared if m not in registry and resolve_metric_key(m, owned) is None]
    extra = sorted(registry - set(declared))
    return missing, extra, source


_SCORED_FIX = (
    "Add the metric to validation.scoring.compute, or remove it from metrics.compute; "
    "validation.scoring.compute must contain every metrics.compute entry."
)


def _refused(message: str) -> WitnessVerdict:
    return WitnessVerdict(
        witness_name=_SCORED,
        passed=False,
        message=message,
        severity=Severity.ERROR,
        category=_CATEGORY,
        stage=Stage.DECLARE,
        tier=Tier.T1,
        yaml_keys=("metrics.compute", "validation.scoring.compute"),
        fix_hint=_SCORED_FIX,
    )


@register_witness(
    _SCORED,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    severity=Severity.ERROR,
    description="Cohort arms: metrics.compute is scored at validation and test (census elsewhere)",
    fix_hint=_SCORED_FIX,
)
def metrics_compute_is_scored(subject: WitnessSubject) -> WitnessVerdict:
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        cohort_metric_refusal,
    )
    from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort

    settings = subject.settings
    cohort = is_kspace_filling_cohort(settings)
    if (refusal := cohort_metric_refusal(settings)) is not None:
        return _refused(refusal)
    strategy_cls = _resolve_strategy(settings)
    if strategy_cls is None:
        return _info(_SCORED, "UNVERIFIED: the strategy did not resolve")
    gap = metric_surface_gap(settings, strategy_cls)
    if gap is None:
        return _info(_SCORED, "UNVERIFIED: no declared metric set, or the computer's default")
    missing, extra, source = gap
    if not missing and not extra:
        return _info(_SCORED, "validation scores exactly the declared metric set")
    explicit = bool(getattr(settings.metrics, "compute", None))
    if (
        cohort
        and missing
        and explicit
        and source == "validation.scoring.compute"
        and validation_uses_metrics_computer(strategy_cls)
    ):
        return _refused(
            f"metrics.compute declares {missing}, which validation.scoring.compute omits: "
            "they are computed on training batches only, and no validation or test pass "
            "reports them."
        )
    return _info(
        _SCORED,
        f"GAP: validation (from {source}) never scores {missing} that the arm declares, and "
        f"scores {extra} that it does not",
    )


@register_witness(
    _SELECTORS,
    category=_CATEGORY,
    stage=Stage.DECLARE,
    tiers=(Tier.T1,),
    subjects=(Subject.SETTINGS,),
    severity=Severity.INFO,
    description="Census: early stopping and the primary metric select on a key validation scores",
    fix_hint="Select on a metric the validation pass scores, or add it to the scored set.",
)
def selectors_name_scored_keys(subject: WitnessSubject) -> WitnessVerdict:
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        cohort_metric_refusal,
    )

    settings = subject.settings
    if cohort_metric_refusal(settings) is not None:  # reported once, by the scored witness
        return _info(_SELECTORS, f"UNVERIFIED: the metric set is refused ({_SCORED})")
    strategy_cls = _resolve_strategy(settings)
    scored = None if strategy_cls is None else _scored(settings, strategy_cls)
    if scored is None:
        return _info(_SELECTORS, "UNVERIFIED: the scored set is not known here")
    registry, owned, _ = scored
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        emitted_validation_keys,
    )

    keys = owned | (emitted_validation_keys(settings, strategy_cls) if registry else frozenset())
    early = getattr(getattr(settings, "early_stopping", None), "metric", None)
    primary = getattr(
        getattr(getattr(settings, "validation", None), "scoring", None), "primary", None
    )
    unscored = [
        f"{where}={name}"
        for where, name in (
            ("early_stopping.metric", early),
            ("validation.scoring.primary", primary),
        )
        if name and resolve_metric_key(str(name), keys) is None
    ]
    if not unscored:
        return _info(_SELECTORS, "every selector names a scored key")
    return _info(_SELECTORS, f"GAP: {', '.join(unscored)} name a key validation never scores")
