"""``validation.sampling.residual``: the mode reader and the one owner of member stochasticity."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from spectramr.config.schemas.residual_sampling import residual_mode, reverse_is_stochastic
from spectramr.config.schemas.validation import ValidationSamplingConfigSchema


def _sampling(mode: str = "calibrated_gaussian") -> ValidationSamplingConfigSchema:
    return ValidationSamplingConfigSchema(
        enable_multistep_cold=True, ensemble_samples=2, residual={"mode": mode}
    )


def test_only_a_declared_string_names_a_mode():
    """PLANTED: a stub (MagicMock host config) or an absent block must read as no residual."""
    assert residual_mode(_sampling()) == "calibrated_gaussian"
    assert residual_mode(ValidationSamplingConfigSchema()) == "none"
    assert residual_mode(SimpleNamespace(enable_multistep_cold=True)) == "none"
    assert residual_mode(None) == "none"
    assert residual_mode(MagicMock()) == "none"


@pytest.mark.parametrize(
    ("sigma", "mode", "stochastic"),
    [
        (0.0, "none", False),
        (None, "none", False),
        (0.05, "none", True),
        (0.0, "calibrated_gaussian", True),
    ],
)
def test_members_differ_under_a_residual_or_reverse_noise(sigma, mode, stochastic):
    sampling = _sampling(mode) if mode != "none" else ValidationSamplingConfigSchema()
    assert reverse_is_stochastic(sigma, sampling) is stochastic


def test_a_residual_with_reverse_noise_is_two_sources_and_raises():
    with pytest.raises(ValueError, match="second source of spread"):
        reverse_is_stochastic(0.05, _sampling())
    with pytest.raises(ValueError, match="not a number"):
        reverse_is_stochastic("loud", _sampling())


def test_only_a_declared_true_makes_a_calibration_pass():
    """PLANTED: a MagicMock config reaches run_training_pipeline's split swap; it is no pass."""
    from spectramr.config.schemas.residual_sampling import residual_calibrating

    assert residual_calibrating(ValidationSamplingConfigSchema(residual={"calibrate": True}))
    assert not residual_calibrating(ValidationSamplingConfigSchema())
    assert not residual_calibrating(MagicMock())
    assert not residual_calibrating(None)
    with pytest.raises(ValueError, match="draws nothing"):
        ValidationSamplingConfigSchema(
            enable_multistep_cold=True,
            ensemble_samples=2,
            residual={"mode": "calibrated_gaussian", "calibrate": True},
        )
