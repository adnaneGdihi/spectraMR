"""Throwaway operations a test registers must not leak into the next test."""

import pytest

from spectramr.infrastructure.checkpoint_ops import registry


@pytest.fixture(autouse=True)
def _restore_registry():
    saved = dict(registry.CHECKPOINT_OPS)
    yield
    registry.CHECKPOINT_OPS.clear()
    registry.CHECKPOINT_OPS.update(saved)
