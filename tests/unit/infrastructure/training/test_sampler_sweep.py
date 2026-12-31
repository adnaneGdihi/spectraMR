"""The sweep seam, and the strategy readers that consume it (stand-in denoisers, no model)."""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.validation import ValidationConfigSchema
from spectramr.infrastructure.training.sampler_sweep import (
    SweepFacts,
    sweep_facts_of,
    sweep_point,
    swept_guidance,
    swept_steps,
)
from spectramr.infrastructure.training.schedulers.diffusion_scheduler import DiffusionScheduler
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.eps_matching import (
    make_alphas_cumprod,
)
from spectramr.infrastructure.training.strategies.field_guided_diffusion_strategy import (
    FieldGuidedDiffusionStrategy,
)
from tests.utils.config_block_stub import block_stub


def test_point_is_read_per_axis_counted_and_cleared() -> None:
    strat = SimpleNamespace()
    assert swept_steps(strat) is None and swept_guidance(strat) is None
    with sweep_point(strat, "nfe", 8) as point:
        assert swept_guidance(strat) is None  # the other axis reads nothing
        assert swept_steps(strat) == 8 and swept_steps(strat) == 8
        assert point.reads == 2
        with pytest.raises(RuntimeError, match="already in force"), sweep_point(strat, "cfg", 2.0):
            pass
    assert swept_steps(strat) is None
    with sweep_point(strat, "cfg", 2.5):
        assert swept_guidance(strat) == 2.5


def test_a_strategy_without_facts_publishes_none() -> None:
    assert sweep_facts_of(object()) == SweepFacts()


class _EpsStandIn(torch.nn.Module):
    """eps toward a field-dependent target; the null field shrinks it, so CFG matters."""

    def __init__(self, acp: torch.Tensor) -> None:
        super().__init__()
        self.acp, self.calls = acp, 0

    def forward(self, x, *, timesteps, field_strength, cond_image, field_cond, contrast_id=None):
        self.calls += 1
        a = self.acp[timesteps].view(-1, 1, 1, 1)
        tgt = cond_image * (0.6 + 0.4 * field_cond.view(-1, 1, 1, 1))
        return (x - a.sqrt() * tgt) / (1 - a).sqrt().clamp_min(1e-4) + 0.3 * torch.tanh(x)


def _field_guided(prob: float = 0.1) -> FieldGuidedDiffusionStrategy:
    strat = object.__new__(FieldGuidedDiffusionStrategy)
    strat._fgd_timesteps, strat._fgd_schedule = 100, "cosine"
    strat._fgd_guidance_prob, strat._fgd_guidance_scale, strat._fgd_sampling_steps = prob, 3.0, 8
    strat._acp_cache = {}
    acp = make_alphas_cumprod(100, "cosine", device=torch.device("cpu"), dtype=torch.float32)
    strat.env = types.SimpleNamespace(generator=_EpsStandIn(acp))
    strat.config = types.SimpleNamespace(validation=block_stub("validation", val_chunk_size=0))
    return strat


def _fgd_forward(strat):
    torch.manual_seed(0)
    src = torch.rand(2, 1, 16, 16, generator=torch.Generator().manual_seed(1))
    return strat._validation_forward(src, {}, field_strength_target=torch.tensor([0.06, 3.0]))


def test_field_guided_reads_both_axes() -> None:
    strat = _field_guided()
    gen = strat.env.generator
    base = _fgd_forward(strat)
    assert gen.calls == 16  # 8 steps x 2 under guidance 3
    for axis, value, calls in (("nfe", 3, 6), ("cfg", 1.0, 8)):
        gen.calls = 0
        with sweep_point(strat, axis, value) as point:
            out = _fgd_forward(strat)
        assert point.reads == 1 and gen.calls == calls
        assert not torch.allclose(out, base)
    # the configured sampler is back once the point is cleared
    assert torch.equal(_fgd_forward(strat), base)
    facts = strat.sampler_sweep_facts()
    assert (facts.field_guided, facts.guidance_trained, facts.max_nfe) == (True, True, 100)
    assert _field_guided(prob=0.0).sampler_sweep_facts().guidance_trained is False


def _diffusion_stub(steps=None):
    return SimpleNamespace(
        num_timesteps=50,
        config=SimpleNamespace(
            validation=block_stub("validation", sampler_steps=steps),
            training=SimpleNamespace(diffusion=SimpleNamespace(sampling_steps=None)),
        ),
    )


def test_diffusion_resolver_takes_the_point_over_the_config() -> None:
    stub = _diffusion_stub(steps=40)
    assert DiffusionTrainingStrategy._resolve_validation_sampling_steps(stub) == 40
    with sweep_point(stub, "nfe", 4) as point:
        assert DiffusionTrainingStrategy._resolve_validation_sampling_steps(stub) == 4
        assert DiffusionTrainingStrategy._consistency_validation_steps(stub) == 4
    assert point.reads == 2


def test_pixel_epsilon_sampler_resamples_per_point() -> None:
    stub = _diffusion_stub()
    stub.scheduler = DiffusionScheduler(
        num_timesteps=50, beta_schedule="linear", device=torch.device("cpu")
    )
    stub._resolve_validation_sampling_steps = types.MethodType(
        DiffusionTrainingStrategy._resolve_validation_sampling_steps, stub
    )
    stub._maybe_condition_on_input = lambda x, **_: x
    stub.generator_model = torch.nn.Identity()  # draws no noise law of its own
    target = torch.linspace(0, 1, 64).reshape(1, 1, 8, 8)
    acp = stub.scheduler.alphas_cumprod
    calls: list[int] = []

    def eps_fn(x, t, _latent, _kw):
        calls.append(int(t[0]))
        a = acp[t].view(-1, 1, 1, 1)
        return (x - a.sqrt() * target * 0.9) / (1 - a).sqrt() + 0.1 * torch.sin(4 * x)

    outs = {}
    for steps in (4, 16):
        calls.clear()
        torch.manual_seed(0)
        with sweep_point(stub, "nfe", steps):
            outs[steps] = DiffusionTrainingStrategy._sample_pixel_epsilon(
                stub, target, {}, target.shape, eps_fn
            )
        assert len(calls) == steps
    assert not torch.allclose(outs[4], outs[16])


class _Gen(torch.nn.Module):
    def __init__(self, **attrs) -> None:
        super().__init__()
        for k, v in attrs.items():
            setattr(self, k, v)


def _facts(model_type: str, gen: torch.nn.Module, *, multistep=False, pixel=False, sampler=""):
    strat = object.__new__(DiffusionTrainingStrategy)
    strat.env = SimpleNamespace(generator=gen)
    strat.num_timesteps, strat._score_sde, strat._pixel_epsilon = 50, None, pixel
    strat.config = SimpleNamespace(
        model=SimpleNamespace(model_type=model_type),
        validation=ValidationConfigSchema(sampling={"enable_multistep_cold": multistep}),
        training=SimpleNamespace(diffusion=SimpleNamespace(inference_sampler=sampler)),
    )
    return strat.sampler_sweep_facts()


def test_diffusion_facts_follow_the_validation_branches() -> None:
    cold = _Gen(sample=lambda **_: None, sampler_sigma=0.0, sampler_seed=None)
    assert (
        _facts("kspace_cold_diffusion", cold, multistep=True).step_consumer == "cold_reverse_path"
    )
    assert _facts("kspace_cold_diffusion", cold).step_consumer is None  # single forward
    noisy = _Gen(sample=lambda **_: None, sampler_sigma=0.1, sampler_seed=None)
    assert _facts("kspace_cold_diffusion", noisy, multistep=True).deterministic is False
    seeded = _Gen(sample=lambda **_: None, sampler_sigma=0.1, sampler_seed=3)
    assert _facts("kspace_cold_diffusion", seeded, multistep=True).deterministic is True

    def ddim(shape, device, num_inference_steps=50):
        return None

    assert _facts("latent_diffusion", _Gen(sample=ddim)).step_consumer == "num_inference_steps"
    assert _facts("latent_diffusion", _Gen(sample=lambda shape, device: None)).step_consumer is None
    assert _facts("ddpm", _Gen(), pixel=True).step_consumer == "pixel_epsilon_ddim"
    consistency = _Gen(multistep_inference=lambda *a, **k: None)
    assert _facts("consistency", consistency).step_consumer == "multistep_inference"
    assert _facts("score", _Gen(generate=lambda x: x)).step_consumer is None
    posterior = _Gen(sample=lambda **_: None, multistep_inference=lambda *a, **k: None)
    assert _facts("score", posterior, sampler="dds").step_consumer is None
    # pixel-epsilon: nfe == horizon would switch to the ancestral step, so the bound is T - 1
    assert _facts("ddpm", _Gen(), pixel=True).max_nfe == 49
    assert _facts("latent_diffusion", _Gen(sample=ddim)).max_nfe == 50
    # x0-trained pixel arms and latent models without sample() run the strategy's own chain
    x0_arm = _facts("score", _Gen(generate=lambda x: x, needs_pixel_chain=True))
    assert (x0_arm.step_consumer, x0_arm.max_nfe) == ("pixel_epsilon_ddim", 49)
    no_sampler = _facts("x_diffusion_latent", _Gen())
    assert (no_sampler.step_consumer, no_sampler.max_nfe) == ("latent_epsilon_ddim", 49)
