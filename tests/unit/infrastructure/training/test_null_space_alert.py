"""S4: the null-space alert, its declared-threshold check and its place in the validation row."""

import dataclasses
import logging
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.null_space_monitor import (
    NullSpaceMonitorConfig,
    check_null_space_threshold_declared,
)
from spectramr.infrastructure.training.null_space_alert import (
    NULL_SPACE_ALERT_COLUMN,
    NullSpaceAlert,
    null_space_alert_row,
)


def test_a_threshold_declared_without_the_metric_in_metrics_compute_raises():
    cfg = {"compute": ["psnr"], "null_space_monitor": {"threshold": 0.3}}
    with pytest.raises(ValueError, match="unobservable_output_fraction"):
        check_null_space_threshold_declared(cfg)


def test_the_alert_writes_its_column_and_does_not_stop_training(caplog):
    with caplog.at_level(logging.ERROR):
        row = NullSpaceAlert(threshold=0.3).check(0.9, epoch=1)
    assert row == {NULL_SPACE_ALERT_COLUMN: 1.0}
    assert any(r.levelno == logging.ERROR for r in caplog.records)


def test_below_the_threshold_and_nan_the_column_reads_zero():
    alert = NullSpaceAlert(threshold=0.3)
    assert alert.check(0.1, epoch=1) == {NULL_SPACE_ALERT_COLUMN: 0.0}
    assert alert.check(float("nan"), epoch=1) == {NULL_SPACE_ALERT_COLUMN: 0.0}


def test_the_alert_and_report_declarations_are_frozen_and_name_the_column():
    assert NULL_SPACE_ALERT_COLUMN == "val_null_space_alert"
    with pytest.raises(dataclasses.FrozenInstanceError):
        NullSpaceAlert(threshold=0.3).threshold = 0.5  # type: ignore[misc]


def test_the_row_is_empty_without_a_monitor_and_reads_the_pooled_column_with_one():
    declared = SimpleNamespace(
        metrics=SimpleNamespace(null_space_monitor=NullSpaceMonitorConfig(threshold=0.3))
    )
    off = SimpleNamespace(metrics=SimpleNamespace(null_space_monitor=None))
    avg = {"unobservable_output_fraction": 0.5}
    assert null_space_alert_row(off, avg, 2) == {}
    assert null_space_alert_row(declared, avg, 2) == {NULL_SPACE_ALERT_COLUMN: 1.0}
    assert null_space_alert_row(declared, {"val_unobservable_output_fraction": 0.1}, 2) == {
        NULL_SPACE_ALERT_COLUMN: 0.0
    }
