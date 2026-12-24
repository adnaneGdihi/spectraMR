"""The validation step: a delegate under ``no_grad`` on the class, a per-call collaborator, ordered stages."""

from __future__ import annotations

import inspect

import pytest

from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    cascade_stamps,
    input_dependence,
    validation_pass,
)

_STAGE_CALLS = ("flatten_5d(", "cascade_setup(", "rung_timestep(", "rung_score(", "epilogue(")


def test_the_delegate_keeps_no_grad_and_builds_the_collaborator_per_call() -> None:
    src = inspect.getsource(DiffusionTrainingStrategy.validation_step)
    assert "DiffusionValidationStep(self).run(" in src
    assert not any("validation_collab" in name for name in vars(DiffusionTrainingStrategy))
    assert (
        DiffusionTrainingStrategy.validation_step.__qualname__
        == "DiffusionTrainingStrategy.validation_step"
    )


def test_stages_run_in_the_original_order_and_the_rung_loop_stays_in_the_orchestrator() -> None:
    src = inspect.getsource(validation_pass._run)
    positions = [src.index(call) for call in _STAGE_CALLS]
    assert positions == sorted(positions)
    assert src.index("for accel, _is_heldout in _severity_points:") < src.index("rung_timestep(")
    assert "continue" in src.split("rung_timestep(")[1].split("rung_score(")[0]


@pytest.mark.parametrize(
    ("module", "name", "static"),
    [
        (cascade_stamps, "_stamp_accel_psnr_gap", True),
        (cascade_stamps, "_stamp_accel_mean", True),
        (cascade_stamps, "_stamp_zf_normalised_mean", True),
        (cascade_stamps, "_configured_validation_metrics", False),
        (input_dependence, "_apply_input_dependence_gate", False),
        (input_dependence, "_cascade_prediction_image", False),
        (input_dependence, "_validation_loss", False),
    ],
)
def test_helpers_are_bound_into_the_class_body(module, name, static) -> None:
    bound = vars(DiffusionTrainingStrategy)[name]
    assert (bound.__func__ if static else bound) is getattr(module, name)
    assert isinstance(bound, staticmethod) is static
