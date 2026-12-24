"""The metric fact: ``metrics.compute``, the ``compute_*`` flags and the resolver's pick."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

__all__ = ["MetricFact", "metric_fact"]


@dataclass(frozen=True)
class MetricFact:
    """``metrics.compute`` (name, canonical name, registered) and the ``compute_*`` flags."""

    compute: tuple[tuple[str, str, bool], ...]
    flags: tuple[tuple[str, bool, bool], ...]
    selected: tuple[str, ...] | None
    sources: tuple[str, ...] = (
        "flag_map.schema_flag_to_metric",
        "MetricsRegistry.is_registered",
        "MetricsRegistry._canonical",
        "MetricsMixin._extract_metrics_from_config",
    )


def metric_fact(settings: Any) -> MetricFact:
    """The metric fact; ``selected`` is ``None`` when the resolver refuses the block."""
    import spectramr.core.metrics  # noqa: F401  (registers the metrics)
    from spectramr.core.metrics.flag_map import schema_flag_to_metric
    from spectramr.core.metrics.registry import MetricsRegistry
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin

    metrics = settings.metrics
    compute = tuple(
        (m, MetricsRegistry._canonical(m), MetricsRegistry.is_registered(m))
        for m in (getattr(metrics, "compute", None) or ())
    )
    flags = tuple(
        (metric, bool(getattr(metrics, flag, False)), MetricsRegistry.is_registered(metric))
        for flag, metric in schema_flag_to_metric().items()
    )
    try:
        # The unbound resolver only keeps a warn-once flag on its receiver.
        selected = tuple(MetricsMixin._extract_metrics_from_config(SimpleNamespace(), metrics))
    except ValueError:
        selected = None
    return MetricFact(compute=compute, flags=flags, selected=selected)
