"""Q8: ``time_callable`` prototype."""

import math
import subprocess
import sys

import pytest
import torch
from torch import nn

from spectramr.core.metrics.profiling_metrics import InferenceLatency
from spectramr.exports.bench.latency import LatencyStats, time_callable

pytestmark = pytest.mark.unit


def test_latency_stats_is_a_frozen_value() -> None:
    stats = LatencyStats(p50_ms=1.0, p95_ms=2.0, mean_ms=1.5, runs=3)
    with pytest.raises(AttributeError):
        stats.runs = 4


def test_time_callable_orders_its_percentiles() -> None:
    stats = time_callable(lambda: sum(range(1000)), warmup=1, runs=5)
    assert stats.runs == 5
    assert 0 < stats.p50_ms <= stats.p95_ms


def test_inference_latency_is_registered_from_a_cold_import_and_needs_a_model() -> None:
    code = (
        "from spectramr.core.metrics.registry import MetricsRegistry as R;"
        "import spectramr.core.metrics;"
        "print(R.is_registered('inference_latency_ms'))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"
    metric = InferenceLatency(n_warmup=1, n_runs=2)
    probe = torch.zeros(1, 4)
    assert math.isnan(metric(probe, probe))
    assert metric(probe, probe, model=nn.Linear(4, 4)) > 0
