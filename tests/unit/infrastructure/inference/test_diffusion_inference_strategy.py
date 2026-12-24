"""Hard DC in ``DiffusionInferenceStrategy.run_inference``: applied per step, or refused."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference.diffusion_inference_strategy import (
    DiffusionInferenceStrategy,
)

H = W = 8


class _StubDenoiser(nn.Module):
    """A 1x1 conv over ``cat([x_t, conditioning])``: 2C in, C out, C = 2 (Re, Im)."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(4, 2, kernel_size=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None, **_: object) -> torch.Tensor:
        return self.proj(x)


def _strategy(*, dc: bool) -> DiffusionInferenceStrategy:
    config = {
        "diffusion": {
            "num_inference_steps": 4,
            "beta_schedule": "linear",
            "in_channels": 2,
            "image_size": H,
            "use_cfg": False,
        },
        "physics": {"data_consistency": {"enabled": dc, "method": "hard"}},
    }
    torch.manual_seed(0)
    return DiffusionInferenceStrategy(_StubDenoiser(), torch.device("cpu"), config)


def _measurement() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    mask = torch.zeros(1, 1, H, W)
    mask[..., ::3] = 1.0
    return torch.randn(1, 2, H, W) * mask, mask


def test_measured_kspace_samples_are_preserved_when_dc_is_on() -> None:
    kspace, mask = _measurement()
    out = _strategy(dc=True).run_inference(kspace, conditional=True, mask=mask)
    on = mask.expand_as(out).bool()
    assert torch.equal(out[on], kspace[on])
    assert not torch.equal(out[~on], torch.zeros_like(out[~on])), "unmeasured bins are sampled"


def test_without_dc_the_measured_samples_are_not_pinned() -> None:
    kspace, mask = _measurement()
    out = _strategy(dc=False).run_inference(kspace, conditional=True, mask=mask)
    on = mask.expand_as(out).bool()
    assert not torch.allclose(out[on], kspace[on])


@pytest.mark.parametrize(
    ("kwargs", "missing"),
    [
        ({"conditional": True}, "mask"),
        ({"mask": torch.ones(1, 1, H, W)}, "conditional=True"),
    ],
)
def test_declared_dc_without_its_inputs_raises(kwargs: dict, missing: str) -> None:
    with pytest.raises(ConfigurationError, match=missing):
        _strategy(dc=True).run_inference(torch.randn(1, 2, H, W), **kwargs)


def test_the_infer_factory_can_build_the_diffusion_strategy() -> None:
    from spectramr.infrastructure.inference.inference_factory import InferenceStrategyFactory

    config = {"diffusion": {"num_inference_steps": 4, "beta_schedule": "linear", "use_cfg": False}}
    strategy = InferenceStrategyFactory.create(
        _StubDenoiser(), torch.device("cpu"), config, "diffusion", output_domain="kspace"
    )
    assert isinstance(strategy, DiffusionInferenceStrategy)
    assert strategy.output_domain == "kspace"


class _Concat(nn.Module):
    """``cat([x_t, condition])`` in, one channel out; the step arrives as ``timesteps``."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(3)
        self.proj = nn.Conv2d(2, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        return self.proj(x) * (1 + timesteps.float().view(-1, 1, 1, 1) / 20)


def _chain_strategy(domain: str = "image", **processing) -> DiffusionInferenceStrategy:
    from spectramr.config.schemas.data import DataConfigSchema

    data = DataConfigSchema(
        dataset_type="kspace",
        processing=processing,
        coils={"processing_mode": "none"},
        acquisition={"phase_encode_axis": -1, "acquired_pe_lines": 5},
    ).model_dump()
    config = {
        "training": {"diffusion": {"timesteps": 20, "noise_schedule": "linear"}},
        "data": data,
    }
    return DiffusionInferenceStrategy(_Concat(), torch.device("cpu"), config, output_domain=domain)


KEYS = [("vol_a", 0), ("vol_a", 1), ("vol_b", 0), ("vol_b", 7)]


@pytest.fixture
def plan(monkeypatch):
    """Install a run seed plan, as ``begin_inference_run`` does; restored after the test."""
    from spectramr.core import seeding

    def install(master: int = 7) -> None:
        monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=master))

    install()
    return install


def _request(steps=None, x0=False):
    from spectramr.infrastructure.training.strategies.diffusion.infer_route import (
        PixelChainRequest,
    )

    return PixelChainRequest(horizon=20, steps=steps, x0_prediction=x0, out_channels=1)


def _sample(strategy, condition, keys, request) -> torch.Tensor:
    return strategy.run_inference(condition, conditional=True, pixel_chain=request, draw_keys=keys)


@pytest.mark.parametrize("steps", [None, 5])
@pytest.mark.parametrize("x0", [True, False])
def test_the_infer_chain_is_the_validation_chain(plan, steps, x0) -> None:
    """Training's scheduler and conditioning, fed the same keyed draws, give the same sample."""
    import types

    from spectramr.infrastructure.training.schedulers.pixel_reverse_chain import (
        sample_pixel_chain,
    )
    from spectramr.infrastructure.training.strategies.diffusion import generator_call
    from spectramr.infrastructure.training.utils.diffusion_mixin import build_training_scheduler

    strategy = _chain_strategy()
    condition = torch.randn(2, 1, 6, 5)
    served = _sample(strategy, condition, KEYS[:2], _request(steps, x0))

    host = types.SimpleNamespace(_condition_on_input_flag=True)
    host._conditions_on_input = types.MethodType(generator_call._conditions_on_input, host)
    model = strategy.model

    def predict(x, t):
        x_in = generator_call._maybe_condition_on_input(
            host,
            x,
            input_batch=condition,
            noisy_images=x,
            is_cold_diffusion=False,
            is_latent_diffusion=False,
        )
        return model(x_in, timesteps=t)

    validated = sample_pixel_chain(
        build_training_scheduler(20, "linear", torch.device("cpu"), 1e-4, 0.02),
        horizon=20,
        steps=steps,
        shape=(2, 1, 6, 5),
        predict=predict,
        x0_prediction=x0,
        draw=strategy._draw(KEYS[:2], 2),
    )
    assert torch.equal(served, validated)


@pytest.mark.parametrize("steps", [None, 5])
def test_the_same_seed_gives_the_same_sample_and_another_seed_does_not(plan, steps) -> None:
    strategy, condition = _chain_strategy(), torch.randn(2, 1, 6, 5)
    first = _sample(strategy, condition, KEYS[:2], _request(steps))
    assert torch.equal(first, _sample(strategy, condition, KEYS[:2], _request(steps)))
    plan(8)
    assert not torch.allclose(first, _sample(strategy, condition, KEYS[:2], _request(steps)))


@pytest.mark.parametrize("steps", [None, 5])
def test_a_sample_does_not_depend_on_batch_size_or_order(plan, steps) -> None:
    strategy, condition = _chain_strategy(), torch.randn(4, 1, 6, 5)
    batched = _sample(strategy, condition, KEYS, _request(steps))
    for row, key in enumerate(KEYS):
        alone = _sample(strategy, condition[row : row + 1], [key], _request(steps))
        assert torch.allclose(alone, batched[row : row + 1], rtol=1e-6, atol=1e-6)
    order = [3, 1, 0, 2]
    shuffled = _sample(strategy, condition[order], [KEYS[i] for i in order], _request(steps))
    assert torch.allclose(shuffled, batched[order], rtol=1e-6, atol=1e-6)


def test_the_chain_consumes_no_global_rng(plan) -> None:
    strategy, condition = _chain_strategy(), torch.randn(2, 1, 6, 5)
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    _sample(strategy, condition, KEYS[:2], _request())
    assert torch.equal(before, torch.random.get_rng_state())


def test_draws_without_a_seed_plan_or_keys_are_refused(monkeypatch) -> None:
    from spectramr.core import seeding

    strategy, condition = _chain_strategy(), torch.randn(1, 1, 6, 5)
    monkeypatch.setattr(seeding, "_ACTIVE", None)
    with pytest.raises(RuntimeError, match="no SeedPlan"):
        _sample(strategy, condition, KEYS[:1], _request())
    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=7))
    with pytest.raises(ValueError, match="one draw key per row"):
        _sample(strategy, condition, None, _request())


def test_the_served_batch_keys_its_draws_and_provenance_names_the_stream(plan) -> None:
    strategy = _chain_strategy()
    strategy._pixel_chain = _request()
    batch = {
        "input": torch.zeros(1, 1, 6, 5),
        "file_id": ["vol_a"],
        "slice_index": torch.tensor([3]),
    }
    assert strategy.sample_kwargs(batch) == {"draw_keys": [("vol_a", 3)]}
    assert strategy.draw_provenance() == {
        "stream": "inference_draw",
        "root": "master",
        "root_seed": 7,
        "scope_keys": ["file_id", "slice"],
        "rank_class": "shared",
    }
    with pytest.raises(ValueError, match="slice_index"):
        strategy.sample_kwargs({"input": torch.zeros(1, 1, 6, 5), "file_id": ["vol_a"]})


def test_the_sample_is_returned_in_loader_input_units_and_kspace_is_not_clamped(plan) -> None:
    strategy = _chain_strategy("kspace", enable_kspace_normalization=True)
    condition = torch.randn(2, 1, 6, 5)
    scale = torch.tensor([10.0, 1000.0])
    kwargs = {"conditional": True, "pixel_chain": _request(4), "draw_keys": KEYS[:2]}
    unit = strategy.infer(condition, kspace_scale=torch.ones(2), **kwargs)
    out = strategy.infer(condition, kspace_scale=scale, **kwargs)
    assert torch.allclose(out, unit * scale.view(-1, 1, 1, 1))
    assert out.abs().max() > 1.0 and out.min() < 0.0, "no [0, 1] remap or clamp on k-space"


def test_a_normalized_arm_without_the_loader_scale_is_refused() -> None:
    strategy = _chain_strategy("kspace", enable_kspace_normalization=True)
    with pytest.raises(ValueError, match="kspace_scale"):
        strategy.preprocess_input(torch.randn(1, 1, 6, 5))


def test_an_undeclared_output_domain_is_refused_at_postprocess() -> None:
    strategy = _chain_strategy()
    strategy.output_domain = None
    with pytest.raises(ValueError, match="output_domain"):
        strategy.postprocess_output(torch.zeros(1, 1, 2, 2))
