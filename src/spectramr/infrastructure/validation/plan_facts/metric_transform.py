"""The metric-transform fact: what ``resolve_metric_transform`` decides from, and its answer.

Read on the audit call shape (the validation block and the metrics block) through
``metric_transform_inputs``, the reader the resolver itself uses; the answer is
``resolve_metric_transform(strict=True)``. The proven model
(``measure/metric_transform``) decides from the same inputs, numbered by
:func:`transform_ids`; the outcome is kept beside them so the differential test can
bind the two. An arm that declares neither key has no fact (``None``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["MetricTransformFact", "metric_transform_fact", "transform_ids"]


@dataclass(frozen=True)
class MetricTransformFact:
    """One arm's declared transforms and the strict resolver's decision on them.

    ``training`` and ``scoring`` are the raw ``metrics.transform`` and
    ``validation.scoring.output_transform`` (``None`` when undeclared); ``default`` is
    the canonical schema default of the latter. ``outcome`` is ``(kind, name)`` with
    kind one of ``suppressed``, ``caller``, ``declared``, ``default``, ``disagreed``,
    ``unknown``; ``None`` when a fact could not be read (``errors``).
    """

    training: Any
    scoring: Any
    suppressed: bool
    default: str | None
    implemented: tuple[str, ...]
    outcome: tuple[str, str | None] | None
    errors: tuple[tuple[str, str], ...] = ()
    sources: tuple[str, ...] = (
        "metric_transform.metric_transform_inputs",
        "metric_transform.scoring_default",
        "metric_transform.IMPLEMENTED_METRIC_TRANSFORMS",
        "metric_transform.resolve_metric_transform",
    )


def transform_ids(implemented: tuple[str, ...]) -> dict[str | None, int]:
    """``0`` for no transform, ``1..k`` for the registered names (sorted); the model's ids."""
    return {None: 0, **{name: n for n, name in enumerate(sorted(implemented), start=1)}}


def outcome_of(resolve: Any) -> tuple[str, str | None]:
    """Run ``resolve()`` (a strict resolver call) and classify its answer."""
    from spectramr.infrastructure.training.utils.metric_transform import (
        MetricTransformDisagreementError,
    )

    try:
        r = resolve()
    except MetricTransformDisagreementError:
        return ("disagreed", None)
    if r.suppressed:
        return ("suppressed", None)
    if not r.is_implemented:
        return ("unknown", None)
    kind = {"caller": "caller", "validation.scoring.output_transform": "declared"}
    return (kind.get(r.source, "default"), r.name)


def metric_transform_fact(settings: Any) -> MetricTransformFact | None:
    """The fact for an arm declaring either key; ``None`` when it declares neither."""
    from spectramr.infrastructure.training.utils import metric_transform as mt

    validation = getattr(settings, "validation", None)
    metrics = getattr(settings, "metrics", None)
    try:
        training, scoring = mt.metric_transform_inputs(validation, metrics)
    except Exception as exc:  # recorded; the resolver raises it itself
        return MetricTransformFact(
            None, None, False, None, (), None, errors=(("inputs", f"{type(exc).__name__}: {exc}"),)
        )
    if training is None and scoring is None:
        return None
    implemented = tuple(sorted(mt.IMPLEMENTED_METRIC_TRANSFORMS))
    suppressed = mt.resolve_metric_transform(validation, metrics).suppressed
    outcome = outcome_of(lambda: mt.resolve_metric_transform(validation, metrics, strict=True))
    return MetricTransformFact(
        training, scoring, suppressed, mt.scoring_default(), implemented, outcome
    )
