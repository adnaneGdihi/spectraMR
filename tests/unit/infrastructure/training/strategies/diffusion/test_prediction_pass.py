"""The validation prediction pass: a delegate on the class, a per-call collaborator, ordered stages."""

from __future__ import annotations

import inspect

import pytest

from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    prediction_maps,
    prediction_pass,
    reverse_trajectory,
    validation_sampling,
)

_STAGE_CALLS = (
    "cold_inputs(",
    "coil_maps(",
    "cold_arm(",
    "latent_arm(",
    "pixel_arm(",
    "generic_arm(",
)


def test_the_delegate_keeps_the_full_signature_and_builds_the_collaborator_per_call() -> None:
    method = DiffusionTrainingStrategy._generate_validation_prediction
    assert "DiffusionValidationPredictor(self).run(" in inspect.getsource(method)
    params = inspect.signature(method).parameters
    assert params["with_second_repetition"].default is False
    assert params["start_timestep"].kind is inspect.Parameter.KEYWORD_ONLY
    assert not any("predictor" in name for name in vars(DiffusionTrainingStrategy))


def test_the_hook_ownership_probes_still_see_a_real_def_in_the_class_body() -> None:
    qualname = DiffusionTrainingStrategy._generate_validation_prediction.__qualname__
    assert qualname == "DiffusionTrainingStrategy._generate_validation_prediction"


def test_stages_run_in_the_original_order_inside_the_draw_scope() -> None:
    src = inspect.getsource(prediction_pass._run)
    positions = [src.index(call) for call in _STAGE_CALLS if call in src]
    assert len(positions) >= 4 and positions == sorted(positions)
    assert src.index("contextlib.ExitStack()") < src.index("try:") < positions[0]


def test_the_chunked_forward_closure_stays_in_the_maps_stage() -> None:
    assert "def _forward_chunked(" in inspect.getsource(prediction_maps)


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (validation_sampling, "_apply_masking_and_verify"),
        (validation_sampling, "_resolve_validation_sampling_steps"),
        (validation_sampling, "sampler_sweep_facts"),
        (validation_sampling, "_consistency_validation_steps"),
        (validation_sampling, "_sample_multistep_chunked"),
        (reverse_trajectory, "_reverse_trajectory_metrics"),
    ],
)
def test_helpers_are_bound_into_the_class_body(module, name) -> None:
    assert vars(DiffusionTrainingStrategy)[name] is getattr(module, name)


def test_sampler_sweep_facts_reaches_the_class_lazily_not_at_import() -> None:
    import ast

    tree = ast.parse(inspect.getsource(validation_sampling))
    module_level = {a.name for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "DiffusionTrainingStrategy" not in module_level
    assert "DiffusionTrainingStrategy" in inspect.getsource(validation_sampling.sampler_sweep_facts)
