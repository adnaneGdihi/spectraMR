"""Timing of one callable (SPEC-LIFECYCLE-001 Q8).

The one owner of the timing loop once implemented; ``InferenceLatency`` would read ``mean_ms``.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LatencyStats:
    """Per-run latencies reduced to the G13 statistics, in milliseconds."""

    p50_ms: float
    p95_ms: float
    mean_ms: float
    runs: int


def time_callable(fn: Callable[[], object], warmup: int, runs: int) -> LatencyStats:
    """Time ``fn`` ``runs`` times after ``warmup`` calls, with ``perf_counter``.

    Host-clock timing for CPU / ONNX Runtime calls, which return synchronously; an accelerator
    path (CUDA events, one sync per run set) is not implemented and nothing here selects it.

    SPEC-LIFECYCLE-001 Q8. Cost class: ``warmup + runs`` calls of ``fn``; one clock read per call.
    """
    if warmup < 0 or runs < 1:
        raise ValueError(f"need warmup >= 0 and runs >= 1, got warmup={warmup}, runs={runs}")
    for _ in range(warmup):
        fn()
    elapsed = np.empty(runs)
    for i in range(runs):
        start = time.perf_counter()
        fn()
        elapsed[i] = time.perf_counter() - start
    ms = elapsed * 1e3
    p50, p95 = np.percentile(ms, [50, 95])
    return LatencyStats(p50_ms=float(p50), p95_ms=float(p95), mean_ms=float(ms.mean()), runs=runs)
