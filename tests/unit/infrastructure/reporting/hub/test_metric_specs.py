"""Metric names become labels, units and groups without losing which way is better."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.reporting.hub.metric_specs import metric_spec, metric_specs


@pytest.mark.parametrize(
    ("name", "label", "unit", "direction", "family"),
    [
        ("psnr", "PSNR", "dB", "higher", "quality"),
        ("sense_psnr", "SENSE PSNR", "dB", "higher", "quality"),
        ("zf_sense_psnr", "SENSE PSNR, zero-filled", "dB", "higher", "input"),
        ("reference_noise_corrected_mse", "Noise-corrected MSE", None, "lower", "repetition"),
        ("band_corrected_mse_high", "Corrected MSE, high band", None, "lower", "band"),
        ("null_space_residual", "Coil null-space residual", None, "lower", "null space"),
        ("loss", "Total loss", None, "lower", "training"),
    ],
)
def test_spec(name: str, label: str, unit: str | None, direction: str, family: str) -> None:
    s = metric_spec(name)
    assert (s.label, s.unit, s.direction, s.family) == (label, unit, direction, family)


def test_unknown_metric_has_words_and_no_better_side() -> None:
    spec = metric_specs(["made_up_thing"])["made_up_thing"]
    assert spec["label"] == "Made up thing"
    assert spec["direction"] is None
