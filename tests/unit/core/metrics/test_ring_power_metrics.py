"""The registered ``ring_*`` metrics."""

from __future__ import annotations

from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.core.metrics.ring_power_metrics import RING_METRICS


def test_every_ring_metric_is_registered() -> None:
    assert len(RING_METRICS) == 15
    for name in RING_METRICS:
        assert MetricsRegistry.is_registered(name)
