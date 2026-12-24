"""SPEC-LIFECYCLE-001 X3: two-registry stage resolver; W0.2 keeps the single-argument train resolver it delegates to."""

import inspect

import pytest

from spectramr.infrastructure.checkpoint_ops.stage_of import lifecycle_stage_of
from spectramr.infrastructure.training import lifecycle_stage as w02


def test_signature_is_kind_and_raw():
    assert list(inspect.signature(lifecycle_stage_of).parameters) == ["kind", "raw"]


def test_w02_stub_signature_drift_is_known():
    # stage_of delegates to W0.2's single-argument resolver for kind 'train', so the form stays.
    assert list(inspect.signature(w02.lifecycle_stage_of).parameters) == ["config"]


def test_train_kind_delegates_to_the_strategy_table():
    raw = {"training": {"training_mode": "ssdu"}}
    assert lifecycle_stage_of("train", raw) == w02.lifecycle_stage_of(raw)
    assert lifecycle_stage_of("train", {"training": {}}) is None


def test_operation_kind_reads_the_registry():
    from spectramr.config.schemas.enums import LifecycleStage

    assert lifecycle_stage_of("operation", {"operation": "ema_select"}) is LifecycleStage.CONSOLIDATE


def test_unknown_operation_raises():
    with pytest.raises(KeyError, match="no_such_op"):
        lifecycle_stage_of("operation", {"operation": "no_such_op"})


def test_unknown_kind_raises():
    with pytest.raises(ValueError, match="campaign"):
        lifecycle_stage_of("campaign", {})  # type: ignore[arg-type]
