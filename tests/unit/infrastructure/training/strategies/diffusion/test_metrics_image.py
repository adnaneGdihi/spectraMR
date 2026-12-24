"""The [Validation Scale] warning covers the reported output, not the t=0 pre-DC probe."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from spectramr.core.curriculum import SHORT_RUN_BYPASS_ITERATIONS
from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    metrics_pass,
    t0_probe,
)
from spectramr.infrastructure.training.strategies.diffusion.metrics_image import (
    record_prediction_scale,
)

# The smoke-run readings of experiment_11_attention_none's pre-DC probe.
_HOT = {
    "pred_above_target_fraction": 0.9999,
    "pred_target_scale_ratio": 4000.0,
    "target_abs_max": 1.0,
}


def _host(step: int = 10**6) -> SimpleNamespace:
    return SimpleNamespace(
        logging_service=MagicMock(),
        loop_state=SimpleNamespace(iteration=step),
        _PRED_SCALE_WARN_FRACTION=DiffusionTrainingStrategy._PRED_SCALE_WARN_FRACTION,
    )


def test_pre_dc_probe_reports_its_scale_through_metrics_only() -> None:
    host, metrics = _host(), {}
    record_prediction_scale(host, metrics, dict(_HOT), pre_dc_probe=True)
    host.logging_service.log_warning.assert_not_called()
    assert metrics["val_pred_target_scale_ratio"] == 4000.0
    assert metrics["val_pred_above_target_fraction"] == 0.9999


def test_cascade_output_at_the_same_ratio_still_warns() -> None:
    host, metrics = _host(), {}
    record_prediction_scale(host, metrics, dict(_HOT), pre_dc_probe=False)
    host.logging_service.log_warning.assert_called_once()
    assert "[Validation Scale]" in host.logging_service.log_warning.call_args.args[0]
    assert metrics["val_pred_target_scale_ratio"] == 4000.0


def test_cascade_output_below_the_fraction_does_not_warn() -> None:
    host = _host()
    cool = {**_HOT, "pred_above_target_fraction": 0.0}
    record_prediction_scale(host, {}, cool, pre_dc_probe=False)
    host.logging_service.log_warning.assert_not_called()


@pytest.mark.parametrize(
    "fn",
    [DiffusionTrainingStrategy._compute_validation_metrics, metrics_pass._run],
)
def test_the_flag_defaults_to_the_cascade_reading(fn) -> None:
    assert inspect.signature(fn).parameters["pre_dc_probe"].default is False


def test_the_t0_probe_declares_itself_pre_dc() -> None:
    assert "pre_dc_probe=True" in inspect.getsource(t0_probe._t0_pre_dc_probe_metrics)


def test_below_the_step_floor_the_scale_message_is_info_not_warning() -> None:
    host = _host(step=SHORT_RUN_BYPASS_ITERATIONS - 1)
    metrics: dict = {}
    record_prediction_scale(host, metrics, dict(_HOT), pre_dc_probe=False)
    host.logging_service.log_warning.assert_not_called()
    host.logging_service.log_info.assert_called_once()
    assert (
        f"step {SHORT_RUN_BYPASS_ITERATIONS - 1}" in host.logging_service.log_info.call_args.args[0]
    )
    assert metrics["val_pred_target_scale_ratio"] == _HOT["pred_target_scale_ratio"]


def test_at_the_step_floor_the_scale_message_warns_once() -> None:
    host = _host(step=SHORT_RUN_BYPASS_ITERATIONS)
    record_prediction_scale(host, {}, dict(_HOT), pre_dc_probe=False)
    host.logging_service.log_warning.assert_called_once()
    host.logging_service.log_info.assert_not_called()


def test_the_probe_stays_exempt_below_the_floor() -> None:
    host = _host(step=1)
    record_prediction_scale(host, {}, dict(_HOT), pre_dc_probe=True)
    host.logging_service.log_warning.assert_not_called()
    host.logging_service.log_info.assert_not_called()
