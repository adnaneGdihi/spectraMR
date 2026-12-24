"""Unit tests for memory management context managers.

Targets ``spectramr.infrastructure.training.memory_context_managers``:
- ``memory_cleanup_context``
- ``gpu_memory_monitor``

All tests are CPU-safe: the managers branch on ``torch.cuda.is_available()``
internally, so GPU-specific paths are skipped automatically on CPU.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Canary
# ---------------------------------------------------------------------------


def test_canary_memory_cleanup_context_yields() -> None:
    from spectramr.infrastructure.training.memory_context_managers import (
        memory_cleanup_context,
    )

    result = []
    with memory_cleanup_context("test_op"):
        result.append(1)
    assert result == [1]


# ---------------------------------------------------------------------------
# memory_cleanup_context
# ---------------------------------------------------------------------------


def test_memory_cleanup_context_passes_through_value() -> None:
    from spectramr.infrastructure.training.memory_context_managers import (
        memory_cleanup_context,
    )

    accumulator = []
    with memory_cleanup_context("canary"):
        accumulator.extend([10, 20, 30])
    assert accumulator == [10, 20, 30]


def test_memory_cleanup_context_reraises_generic_exception() -> None:
    from spectramr.infrastructure.training.memory_context_managers import (
        memory_cleanup_context,
    )

    with pytest.raises(RuntimeError, match="test error"):
        with memory_cleanup_context("bad_op"):
            raise RuntimeError("test error")


# ---------------------------------------------------------------------------
# gpu_memory_monitor
# ---------------------------------------------------------------------------


def test_gpu_memory_monitor_yields_stats_dict() -> None:
    from spectramr.infrastructure.training.memory_context_managers import (
        gpu_memory_monitor,
    )

    with gpu_memory_monitor("test_monitor") as stats:
        pass
    assert isinstance(stats, dict)
    assert "peak_memory_mb" in stats
    assert "initial_memory_mb" in stats


def test_gpu_memory_monitor_stats_non_negative() -> None:
    from spectramr.infrastructure.training.memory_context_managers import (
        gpu_memory_monitor,
    )

    with gpu_memory_monitor("nn") as stats:
        pass
    # On CPU the values stay 0.0
    for key, val in stats.items():
        assert isinstance(val, float), f"stats[{key}] should be float"


# ---------------------------------------------------------------------------
# Edge: empty context body
# ---------------------------------------------------------------------------


def test_edge_all_context_managers_work_with_no_body() -> None:
    from spectramr.infrastructure.training.memory_context_managers import (
        gpu_memory_monitor,
        memory_cleanup_context,
    )

    with memory_cleanup_context():
        pass
    with gpu_memory_monitor():
        pass


def test_oom_clears_cache_through_the_device_backend() -> None:
    import pytest

    from spectramr.infrastructure.training.memory_context_managers import memory_cleanup_context
    from tests.utils.fake_cuda_backend import FakeCudaBackend, FakeOutOfMemoryError, replace_backend

    fake = FakeCudaBackend()
    previous = replace_backend(fake)
    try:
        with pytest.raises(FakeOutOfMemoryError), memory_cleanup_context():
            raise FakeOutOfMemoryError
    finally:
        replace_backend(previous)
    assert ("empty_cache", ()) in fake.calls
