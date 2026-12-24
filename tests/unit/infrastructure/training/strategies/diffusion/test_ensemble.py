"""Ensemble and residual-calibration helpers are module functions bound into the strategy class body."""

from __future__ import annotations

import inspect

import pytest

from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    ensemble,
    residual_calibration,
    residual_scoring,
)

_BOUND = [
    (ensemble, "_resolve_validation_ensemble"),
    (ensemble, "_sample_ensemble_chunked"),
    (ensemble, "_ensemble_std_in_metric_domain"),
    (ensemble, "_ensemble_metrics"),
    (ensemble, "_maybe_hallucination_metrics"),
    (residual_calibration, "_resolve_residual_ensemble"),
    (residual_calibration, "bind_residual_checkpoint"),
    (residual_calibration, "_residual_accelerations"),
    (residual_calibration, "_draw_residual_members"),
    (residual_calibration, "_residual_key"),
    (residual_calibration, "_calibration_support"),
    (residual_calibration, "finish_residual_calibration"),
    (residual_scoring, "_scoring_noise_covariance"),
    (residual_scoring, "_scoring_noise_factor"),
    (residual_scoring, "_residual_references"),
]


@pytest.mark.parametrize(("module", "name"), _BOUND)
def test_the_member_is_the_module_function_and_stays_a_class_attribute(module, name) -> None:
    assert vars(DiffusionTrainingStrategy)[name] is getattr(module, name)
    assert (
        inspect.getsource(getattr(DiffusionTrainingStrategy, name))
        .lstrip()
        .startswith(f"def {name}(")
    )


def test_a_subclass_override_still_wins_over_the_binding() -> None:
    class Sub(DiffusionTrainingStrategy):
        def _residual_key(self, *args, **kwargs):
            return "overridden"

    assert Sub._residual_key is not DiffusionTrainingStrategy._residual_key
