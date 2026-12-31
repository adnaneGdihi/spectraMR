"""The validation prediction pass: a delegate on the class, a per-call collaborator, ordered stages."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.schedulers.diffusion_scheduler import DiffusionScheduler
from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    prediction_maps,
    prediction_pass,
    reverse_trajectory,
    validation_sampling,
)
from spectramr.infrastructure.training.strategies.diffusion.prediction_latent import latent_arm
from spectramr.infrastructure.training.strategies.diffusion.prediction_type import (
    samples_through_pixel_chain,
)
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import get_model_class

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


@pytest.mark.parametrize(
    ("model_type", "expected"),
    [
        ("score_based_diffusion", True),
        ("laplace_diffusion_generator", True),
        ("rician_diffusion", True),
        ("diffusion_sr", True),
        ("enhanced_deep_unet", True),
        ("image_cold_diffusion", False),
        ("consistency_model", False),
    ],
)
def test_a_generate_that_reads_x0_as_noise_is_sampled_by_the_strategy_chain(
    model_type, expected
) -> None:
    """These arms train on the clean image, and ``generate`` stepped with the output as noise."""
    populate_model_registry()
    assert samples_through_pixel_chain(get_model_class(model_type)) is expected


def test_a_latent_model_without_a_sampler_validates_on_a_decoded_sample_not_on_its_noise() -> None:
    """A perfect noise predictor must return the clean image; one forward returned the noise."""
    clean = torch.zeros(1, 1, 8, 8)
    clean[..., 2:6, 2:6] = 0.7
    scheduler = DiffusionScheduler(num_timesteps=100, beta_schedule="linear", device="cpu")  # ty: ignore[invalid-argument-type]

    def perfect_eps(z, t, _latent, _kwargs):
        ab = scheduler.alphas_cumprod[t].view(-1, 1, 1, 1)
        return (z - ab.sqrt() * clean) / (1.0 - ab).sqrt()

    class _Latent(torch.nn.Module):
        encode_to_latent = staticmethod(lambda x: x)
        decode_from_latent = staticmethod(lambda z: z)

    host = SimpleNamespace(
        generator_model=_Latent(),
        scheduler=scheduler,
        num_timesteps=100,
        _resolve_validation_sampling_steps=lambda: 10,
        q_sample=scheduler.q_sample,
    )
    ctx = prediction_pass.PredictionContext()
    ctx._forward_chunked = perfect_eps
    ctx.gen_kwargs = {}
    ctx.model_input = clean
    ctx.target_batch = clean
    ctx.timestep = torch.tensor([50])
    latent_arm(host, ctx)
    assert (ctx.hr_fakes - clean).abs().max() < 1e-3


@pytest.mark.parametrize("reads", [False, True])
def test_an_unread_parameterization_key_raises(reads: bool) -> None:
    from types import SimpleNamespace

    from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.diffusion import prediction_type as pt

    diffusion = DiffusionTrainingConfigSchema(parameterization="epsilon")
    strategy = SimpleNamespace(
        config=SimpleNamespace(
            training=SimpleNamespace(diffusion=diffusion), model=SimpleNamespace(model_type="unet")
        ),
        _declared_prediction_type=lambda: None,
        _is_latent_diffusion=lambda: False,
        reads_parameterization=reads,
    )
    if reads:
        pt._validate_prediction_type(strategy)
        return
    with pytest.raises(ConfigurationError, match="prediction_type"):
        pt._validate_prediction_type(strategy)
