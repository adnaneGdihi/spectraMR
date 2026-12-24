"""The parallel-resolution mixin split out of ``director`` (behaviour with no ``parallel`` block)."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.infrastructure.training.builders.director import TrainingEnvironmentDirector
from spectramr.infrastructure.training.builders.director_parallel import (
    ParallelResolutionMixin,
)


def _bare(parallel):
    obj = ParallelResolutionMixin()
    obj._config = SimpleNamespace(parallel=parallel)
    obj._device = None
    return obj


def test_director_inherits_the_mixin():
    assert issubclass(TrainingEnvironmentDirector, ParallelResolutionMixin)


def test_no_parallel_block_resolves_to_no_plugin():
    assert _bare(None)._resolve_parallel() == (None, None)
    assert _bare(SimpleNamespace(strategy="none"))._resolve_parallel() == (None, None)


def test_no_parallel_block_passes_the_compat_gate():
    _bare(None)._enforce_parallel_compat()
