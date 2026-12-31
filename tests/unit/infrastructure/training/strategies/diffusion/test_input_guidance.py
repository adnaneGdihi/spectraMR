"""Condition dropout, guidance and the measured starting state of the pixel chain."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.schedulers.diffusion_scheduler import DiffusionScheduler
from spectramr.infrastructure.training.schedulers.pixel_reverse_chain import sample_pixel_chain
from spectramr.infrastructure.training.strategies.diffusion.input_guidance import (
    chain_start,
    drop_condition,
    guidance_weight,
)

T = 20


def _host(**diffusion):
    block = DiffusionTrainingConfigSchema(timesteps=T, **diffusion)
    return SimpleNamespace(
        config=SimpleNamespace(training=SimpleNamespace(diffusion=block)),
        num_timesteps=T,
        _conditions_on_input=lambda: block.condition_on_input,
    )


def test_a_declared_probability_drops_that_share_of_the_conditions() -> None:
    torch.manual_seed(0)
    dropped = drop_condition(
        _host(condition_on_input=True, cond_drop_prob=0.25), torch.ones(4000, 1, 2, 2)
    )
    per_sample = dropped.flatten(1)
    assert bool((per_sample == per_sample[:, :1]).all())
    assert per_sample[:, 0].mean().item() == pytest.approx(0.75, abs=0.03)


def test_an_undeclared_probability_drops_nothing() -> None:
    condition = torch.ones(8, 1, 2, 2)
    assert drop_condition(_host(condition_on_input=True), condition) is condition


def test_guidance_counts_only_when_declared_and_needs_dropout() -> None:
    conditioned = {"timesteps": T, "condition_on_input": True}
    assert guidance_weight(DiffusionTrainingConfigSchema(**conditioned)) == 1.0  # ty: ignore[invalid-argument-type]
    guided = DiffusionTrainingConfigSchema(**conditioned, guidance_scale=3.0, cond_drop_prob=0.1)  # ty: ignore[invalid-argument-type]
    assert guidance_weight(guided) == 3.0
    with pytest.raises(ConfigurationError, match="cond_drop_prob"):
        guidance_weight(DiffusionTrainingConfigSchema(**conditioned, guidance_scale=3.0))  # ty: ignore[invalid-argument-type]


def test_the_measured_start_ties_the_sample_to_the_input() -> None:
    """A perfect denoiser of nothing keeps the start visible; pure noise carries no input."""
    scheduler = DiffusionScheduler(num_timesteps=T, beta_schedule="linear")
    image = torch.full((1, 1, 8, 8), 5.0)

    def run(start):
        torch.manual_seed(0)
        return sample_pixel_chain(
            scheduler,
            horizon=T,
            steps=None,
            shape=image.shape,
            predict=lambda x, t: torch.zeros_like(x),
            x0_prediction=False,
            start=start,
        )

    assert run((image, 3)).mean() - run((torch.zeros_like(image), 3)).mean() > 4.0
    assert chain_start(_host(denoise_from_timestep=3), image) == (image, 3)
    assert chain_start(_host(), image) is None


@pytest.mark.parametrize("extra", [{"condition_on_input": True}, {}])
def test_a_measured_start_that_cannot_apply_raises(extra) -> None:
    step = 3 if extra else T
    with pytest.raises(ConfigurationError, match="denoise_from_timestep"):
        chain_start(_host(denoise_from_timestep=step, **extra), torch.zeros(1, 1, 8, 8))


def test_a_measured_start_outside_the_pixel_chain_raises() -> None:
    from spectramr.infrastructure.training.strategies.diffusion import prediction_type

    def host(chain: bool, latent: bool = False):
        built = _host(denoise_from_timestep=3)
        built.config.model = SimpleNamespace(model_type="unet")
        built._declared_prediction_type = lambda: None
        built._is_latent_diffusion = lambda: latent
        built._is_cold_diffusion = lambda: False
        built.generator_model = SimpleNamespace(needs_pixel_chain=chain)
        return built

    prediction_type._validate_prediction_type(host(chain=True))
    for refused in (host(chain=False), host(chain=True, latent=True)):
        with pytest.raises(ConfigurationError, match="denoise_from_timestep"):
            prediction_type._validate_prediction_type(refused)


def test_a_generator_that_owns_its_objective_drops_the_condition_and_refuses_guidance() -> None:
    from spectramr.infrastructure.training.strategies.diffusion.losses_own_objective import (
        input_condition,
    )

    generator = SimpleNamespace(condition_channels=1)
    torch.manual_seed(0)
    declared = {"condition_on_input": True, "cond_drop_prob": 0.5}
    dropped = input_condition(_host(**declared), generator, torch.ones(200, 1, 2, 2))
    assert 0 < int((dropped.flatten(1).sum(1) == 0).sum()) < 200  # ty: ignore[missing-union-attribute]
    with pytest.raises(ConfigurationError, match="guidance_scale"):
        input_condition(_host(**declared, guidance_scale=3.0), generator, torch.ones(2, 1, 2, 2))
