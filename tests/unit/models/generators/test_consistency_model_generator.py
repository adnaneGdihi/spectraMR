"""Timestep handling of ``ConsistencyModelGenerator``."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.consistency_model_generator import ConsistencyModelGenerator

HORIZON = 1000


def _model(**kwargs) -> ConsistencyModelGenerator:
    torch.manual_seed(0)
    return ConsistencyModelGenerator(
        in_channels=2, out_channels=2, features=[8, 16], time_embedding_dim=16, **kwargs
    ).eval()


def test_every_integer_timestep_lands_on_the_schedule() -> None:
    """An integer step used to be read as unit time, giving a negative sigma from t = 2 on."""
    model = _model(num_timesteps=HORIZON)
    sigma = model.t_to_sigma(model._unit_time(torch.arange(HORIZON)))
    assert bool((sigma >= model.sigma_min * (1 - 1e-5)).all())
    assert bool((sigma <= model.sigma_max * (1 + 1e-5)).all())
    assert bool((sigma[1:] >= sigma[:-1]).all())


def test_the_output_depends_on_the_input_at_mid_horizon() -> None:
    model = _model(num_timesteps=HORIZON)
    t = torch.full((2,), HORIZON // 2)
    a, b = torch.randn(2, 2, 16, 16), torch.randn(2, 2, 16, 16)
    with torch.no_grad():
        assert (model(a, t) - model(b, t)).abs().max() > 1e-3


def test_the_default_step_is_the_highest_noise_level() -> None:
    """``forward(x)`` documents sigma_max; it used to sit at sigma_min and return x."""
    model = _model()
    assert model.t_to_sigma(torch.ones(1)).item() == pytest.approx(model.sigma_max, rel=1e-4)
    assert model.t_to_sigma(torch.zeros(1)).item() == pytest.approx(model.sigma_min, rel=1e-4)
    x = torch.randn(2, 2, 16, 16)
    with torch.no_grad():
        assert (model(x) - x).abs().max() > 0.1


@pytest.mark.parametrize(
    "t",
    [
        torch.full((2,), HORIZON),
        torch.full((2,), -1),
        torch.full((2,), 500.0),
        torch.full((2,), -0.1),
    ],
)
def test_an_out_of_range_timestep_raises(t: torch.Tensor) -> None:
    model = _model(num_timesteps=HORIZON)
    with pytest.raises(ValueError, match="timestep outside"):
        model(torch.randn(2, 2, 16, 16), t)


def test_an_integer_timestep_without_a_horizon_raises() -> None:
    with pytest.raises(ValueError, match="num_timesteps"):
        _model()(torch.randn(2, 2, 16, 16), torch.full((2,), 5))


def test_training_checks_the_range_once() -> None:
    """The training step carries no per-step host sync after the first call."""
    model = _model(num_timesteps=HORIZON).train()
    x = torch.randn(2, 2, 16, 16)
    model(x, torch.full((2,), 5))
    assert model._train_range_checked
    model(x, torch.full((2,), HORIZON + 5))  # not re-checked in training
    with pytest.raises(ValueError, match="timestep outside"):
        model.eval()(x, torch.full((2,), HORIZON + 5))


@pytest.mark.parametrize("dim", [8, 16, 33, 64, 128])
def test_timestep_embedding_bit_identical_to_pre_shared_ladder(dim):
    import torch

    from spectramr.models.generators.consistency_model_generator import ConsistencyUNet
    half = dim // 2
    t = torch.linspace(0.0, 999.0, 5)
    freqs = torch.exp(torch.arange(half) * -(torch.log(torch.tensor(10000.0)) / (half - 1)))
    args = t[:, None] * freqs[None, :]
    want = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    got = ConsistencyUNet.get_timestep_embedding(None, t, dim)
    assert torch.equal(got[:, : 2 * half], want)
