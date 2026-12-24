"""A cascade mean keeps the not-applicable marker only when every rung carries it."""

from __future__ import annotations

import math

from spectramr.core.metrics.outcome import NotApplicableSample
from spectramr.infrastructure.training.strategies.diffusion import cascade_stamps

LEVELS = [2, 4]


def _na() -> NotApplicableSample:
    return NotApplicableSample("no_anatomy_under_the_coil_maps")


def test_the_mean_of_a_column_not_applicable_on_every_rung_is_not_applicable() -> None:
    metrics = {"val_bias_squared_2x": _na(), "val_bias_squared_4x": _na()}
    cascade_stamps._stamp_accel_mean(metrics, LEVELS, ["bias_squared"])
    assert isinstance(metrics["val_bias_squared_mean"], NotApplicableSample)


def test_a_mix_of_rungs_keeps_the_nan_arithmetic() -> None:
    metrics = {"val_bias_squared_2x": _na(), "val_bias_squared_4x": 1.0}
    cascade_stamps._stamp_accel_mean(metrics, LEVELS, ["bias_squared"])
    mean = metrics["val_bias_squared_mean"]
    assert math.isnan(mean) and not isinstance(mean, NotApplicableSample)


def test_finite_rungs_average_as_before() -> None:
    metrics = {"val_psnr_2x": 30.0, "val_psnr_4x": 20.0}
    cascade_stamps._stamp_accel_mean(metrics, LEVELS)
    assert metrics["val_psnr_mean"] == 25.0


def test_the_zero_filled_ratio_mean_is_not_applicable_when_every_rung_is() -> None:
    metrics = {
        "val_hfen_2x": _na(),
        "val_hfen_4x": _na(),
        "val_zf_hfen_2x": 1.0,
        "val_zf_hfen_4x": 2.0,
    }
    cascade_stamps._stamp_zf_normalised_mean(metrics, LEVELS)
    assert isinstance(metrics["val_hfen_vs_zf_mean"], NotApplicableSample)
