"""The model-input preparation: a delegate on the class, a per-call collaborator, ordered stages."""

from __future__ import annotations

import inspect

import pytest

from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    coil_maps,
    inputs_pass,
)

_STAGE_CALLS = (
    "normalize_cold_kspace(",
    "flatten_and_log_shapes(",
    "timesteps_and_forward_process(",
    "resolve_smaps(",
    "declare_model_input(",
)


def test_the_delegate_builds_the_collaborator_per_call_and_keeps_the_signature() -> None:
    method = DiffusionTrainingStrategy._prepare_diffusion_inputs
    assert "DiffusionInputPreparer(self).run(" in inspect.getsource(method)
    assert list(inspect.signature(method).parameters)[:3] == ["self", "input_batch", "target_batch"]
    assert not any("preparer" in name for name in vars(DiffusionTrainingStrategy))


def test_the_timestep_draw_precedes_the_forward_process_and_both_precede_the_smaps() -> None:
    src = inspect.getsource(inputs_pass._run)
    positions = [src.index(call) for call in _STAGE_CALLS]
    assert positions == sorted(positions)


@pytest.mark.parametrize(
    ("name", "static"),
    [
        ("_estimate_smaps_from_acs", False),
        ("_smaps_from_measured_input", False),
        ("_kspace_log_scaled_for_maps", False),
        ("_training_metric_smaps", False),
        ("_acquired_plane_of", False),
        ("_contrast_idx_from_batch", True),
        ("_written_support_of", True),
    ],
)
def test_coil_map_helpers_are_bound_into_the_class_body(name, static) -> None:
    bound = vars(DiffusionTrainingStrategy)[name]
    assert (bound.__func__ if static else bound) is getattr(coil_maps, name)
    assert isinstance(bound, staticmethod) is static
