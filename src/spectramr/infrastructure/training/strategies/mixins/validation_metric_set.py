"""Which metrics validation scores for an arm: the one owner of that decision.

``MetricsMixin._get_validation_metrics_computer`` builds its computer from this, and the
audit's metric-surface census reads the same function, so the census can never describe
a set the run does not score. Test passes run the same ``validation_step`` and score the
same set.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from spectramr.core.segmentation import SCORE_KEY

__all__ = [
    "ValidationMetricSet",
    "cohort_metric_refusal",
    "emitted_validation_keys",
    "scoring_compute_names",
    "training_metric_names",
    "validation_metric_set",
]


_RUNG_SUFFIX = re.compile(r"_(?:\d+x|mean)$")


@dataclass(frozen=True)
class ValidationMetricSet:
    """The registry names the computer builds, and where the decision came from."""

    registry: tuple[str, ...]
    emitted: frozenset[str]
    source: str


def scoring_compute_names(declared: Any) -> list[str] | None:
    """``validation.scoring.compute`` as names; the dict form keeps only True entries."""
    if declared is None:
        return None
    if isinstance(declared, dict):
        return [str(k) for k, on in declared.items() if on]
    return [str(n) for n in declared]


def training_metric_names(names: Iterable[str]) -> list[str]:
    """Those of ``names`` a training step can score.

    It holds a prediction and a target; a metric that needs a ``MetricContext`` field (mask, coil
    maps, measured k-space) reads NaN there and is scored at validation only.
    """
    from spectramr.core.metrics.registry import MetricsRegistry

    return [name for name in names if not MetricsRegistry.needs(name)]


def cohort_metric_refusal(config: Any) -> str | None:
    """Why a k-space filling cohort arm's metric names are refused; None elsewhere."""
    from spectramr.core.metrics.retired_names import retired_metric_refusal
    from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort

    return retired_metric_refusal(config) if is_kspace_filling_cohort(config) else None


def validation_metric_set(config: Any, strategy_cls: type) -> ValidationMetricSet:
    """The validation metric set ``strategy_cls`` scores under ``config``.

    A non-empty ``validation.scoring.compute`` is the answer (its registry part; names
    the strategy emits are its own), and it raises on a name nothing owns or a metric
    named twice. An empty one scores no registry metric. Without it, the ``metrics``
    block decides through ``_extract_metrics_from_config``. A k-space cold-diffusion
    cohort arm that declares ``kspace_error`` on either surface raises.
    """
    from spectramr.core.metrics.registry import MetricsRegistry
    from spectramr.core.metrics.validation_names import selected_validation_metrics
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
        MetricsMixin,
        universal_validation_keys,
    )

    if (refusal := cohort_metric_refusal(config)) is not None:
        raise ValueError(refusal)
    capabilities = getattr(strategy_cls, "capabilities", None)
    emitted = frozenset(getattr(capabilities, "emitted_metrics", frozenset()) or ())
    val_config = getattr(config, "validation", None)
    scoring = getattr(val_config, "scoring", None) if val_config else None
    declared = scoring_compute_names(getattr(scoring, "compute", None))
    if declared:
        registry = selected_validation_metrics(
            declared,
            emitted,
            MetricsRegistry.is_registered,
            universal=universal_validation_keys(strategy_cls),
            canonical=MetricsRegistry._canonical,
        )
        return ValidationMetricSet(tuple(registry), emitted, "validation.scoring.compute")
    if declared is not None:
        return ValidationMetricSet((), emitted, "validation.scoring.compute")
    # The unbound resolver only keeps a warn-once flag on its receiver; it raises on a
    # missing metrics block rather than inventing a default set.
    names = MetricsMixin._extract_metrics_from_config(SimpleNamespace(), config.metrics)
    return ValidationMetricSet(tuple(names), emitted, "metrics")


def emitted_validation_keys(config: Any, strategy_cls: type) -> frozenset[str]:
    """Every ``val_`` key the validation pass of ``strategy_cls`` writes under ``config``.

    Registry metrics are written bare, or once per rung of the cascade ladder plus a
    ``_mean`` when the strategy emits rung keys only (its declared ``emitted_metrics`` are
    then also written per rung); the declared keys themselves and the universal keys come on top. Monitors resolve against
    this set through ``metric_keys.resolve_metric_key``.
    """
    from spectramr.core.cascade_levels import resolve_cascade_levels
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
        universal_validation_keys,
    )

    chosen = validation_metric_set(config, strategy_cls)
    names = [f"val_{m.removeprefix('val_')}" for m in chosen.registry]
    if strategy_cls.validation_emits_rung_keys_only(config):
        levels = resolve_cascade_levels(config.validation)
        # A declared key is written per rung and as the cascade mean (selection_guard_excess).
        names += sorted(chosen.emitted)
        # Only a bare key is expanded; one that already names its rung stays as declared.
        bare = [n for n in names if not _RUNG_SUFFIX.search(n)]
        rungs = [f"{n}_{int(r)}x" for n in bare for r in levels]
        kept = [n for n in names if _RUNG_SUFFIX.search(n)]
        names = [*rungs, *(f"{n}_mean" for n in bare), *kept] if levels else []
        names += sorted(chosen.emitted)
    validation = getattr(config, "validation", None)
    scoring = getattr(validation, "scoring", None)
    if getattr(scoring, "downstream_segmentation", None) is not None:
        names.append(f"val_{SCORE_KEY}")
    return frozenset(names) | chosen.emitted | universal_validation_keys(strategy_cls)
