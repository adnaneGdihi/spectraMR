"""Which configured validation metrics a strategy can actually score (#2703).

A metric that declares it needs context (coil maps, the measurement, an alternate input)
raises without it. Only some validation paths build that context: the shared
``ModelValidationMixin`` path for every metric whose needs it can fill, and diffusion for
its fixed set of trust functionals. A context metric configured on any other strategy
raises inside that strategy's validation step, where ``gan.py`` turns the exception into a
warning and drops every validation metric of the run.

This module answers the question from the strategy CLASS, so the audit can refuse the
combination before a job is submitted.
"""

from __future__ import annotations

from collections.abc import Iterable

from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.sense_image_metrics import SENSE_TRANSFORMS


def configured_metric_names(config: object) -> list[str]:
    """The metric names ``validation.scoring.compute`` lists, specs reduced to their names."""
    validation = getattr(config, "validation", None)
    scoring = getattr(validation, "scoring", None)
    compute = getattr(scoring, "compute", None) or []
    return [m if isinstance(m, str) else str(getattr(m, "name", m)) for m in compute]


#: Metric output transforms that read the coil maps off the validation batch. Only the
#: shared validation path and a class with ``passes_batch_to_metric_transform`` hand
#: ``_metric_transform_views`` that batch; any other strategy calls it with the tensors
#: alone, so the transform raises ``SenseMapsMissingError`` in the validation step (#2703).
BATCH_MAP_TRANSFORMS: frozenset[str] = SENSE_TRANSFORMS

#: A metric whose only need is the batch's coil maps; whether a strategy routes it is
#: whether it hands the batch to the metric transform.
_BATCH_MAP_PROBE_METRIC = "sense_psnr"


def configured_output_transform(config: object) -> str | None:
    """The transform validation will run, as ``resolve_metric_transform`` decides it.

    ``None`` when none runs, including under ``domain: none`` suppression.
    """
    from spectramr.infrastructure.training.utils.metric_transform import (
        resolve_metric_transform,
    )

    validation = getattr(config, "validation", None)
    return resolve_metric_transform(validation, getattr(config, "metrics", None)).name


def scores_output_transform(strategy_cls: type) -> bool:
    """Whether ``strategy_cls``'s validation calls the metric-transform dispatcher at all."""
    return bool(getattr(strategy_cls, "scores_output_transform", True))


def unrouted_output_transform(strategy_cls: type, transform: str | None) -> str | None:
    """``transform`` when ``strategy_cls`` cannot apply it -- its validation never calls the
    dispatcher, or the transform needs the batch's coil maps and the class does not pass the
    batch on; otherwise ``None``."""
    from spectramr.infrastructure.training.utils.metric_transform import (
        canonical_metric_transform,
    )

    if canonical_metric_transform(transform) is None:
        return None
    if not scores_output_transform(strategy_cls):
        return transform
    if transform not in BATCH_MAP_TRANSFORMS:
        return None
    if getattr(strategy_cls, "passes_batch_to_metric_transform", False):
        return None
    routes = getattr(strategy_cls, "routes_context_metric", None)
    return None if callable(routes) and routes(_BATCH_MAP_PROBE_METRIC) else transform


def unrouted_context_metrics(strategy_cls: type, names: Iterable[str]) -> list[str]:
    """Configured context metrics that ``strategy_cls`` never gives their context.

    A class without ``routes_context_metric`` routes nothing. A name unknown to the
    registry needs no context as far as the registry can say; the metric-name audit owns it.
    """
    routes = getattr(strategy_cls, "routes_context_metric", None)
    return [
        name
        for name in names
        if MetricsRegistry.needs_context(name) and not (callable(routes) and routes(name))
    ]


def _shares_validation_path(strategy_cls: type) -> bool:
    """Whether ``strategy_cls`` routes through ``ModelValidationMixin``'s own predicate."""
    from spectramr.infrastructure.training.strategies.mixins.model_validation import (
        ModelValidationMixin,
    )

    routes = getattr(strategy_cls, "routes_context_metric", None)
    shared = ModelValidationMixin.routes_context_metric.__func__  # type: ignore[attr-defined]
    return getattr(routes, "__func__", None) is shared


def shared_path_missing_fields(name: str) -> tuple[str, ...]:
    """The fields ``name`` needs that the shared validation path cannot supply."""
    from spectramr.infrastructure.training.strategies.mixins.validation_context import (
        SUPPLIED_FIELDS,
    )

    return tuple(sorted(set(MetricsRegistry.needs(name)) - SUPPLIED_FIELDS))


def missing_context_fields(strategy_cls: type, name: str) -> tuple[str, ...]:
    """The context fields ``strategy_cls`` does not hand ``name``.

    On the shared path that is what ``SUPPLIED_FIELDS`` lacks; any other strategy that
    does not route ``name`` hands it none of its needs.
    """
    if _shares_validation_path(strategy_cls):
        return shared_path_missing_fields(name)
    return tuple(sorted(MetricsRegistry.needs(name)))
