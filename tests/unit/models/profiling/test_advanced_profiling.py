"""advanced_profiling keeps the profilers and no second gradient-checkpointing owner.

The model's ``set_grad_checkpointing`` is the one owner (#1333); the generic
layer-patching helper that lived here had no caller after that.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from spectramr.models.profiling import advanced_profiling as ap


def test_profilers_that_profiling_state_imports_remain() -> None:
    for name in ("MemoryTracker", "NVTXProfiler", "ProfilingConfig"):
        assert hasattr(ap, name)


def test_no_second_checkpointing_owner() -> None:
    assert not hasattr(ap, "GradientCheckpointing")
    assert not hasattr(ap, "apply_memory_optimizations")


def test_memory_stats_uses_the_device_backend() -> None:
    from tests.utils.fake_cuda_backend import FakeCudaBackend, replace_backend

    fake = FakeCudaBackend()
    original = replace_backend(fake)
    try:
        stats = ap.MemoryTracker(ap.ProfilingConfig()).get_memory_stats()
        assert stats["gpu_allocated"] == fake.allocated / 1024**3
        assert stats["gpu_max_allocated"] == fake.peak / 1024**3
    finally:
        replace_backend(original)
