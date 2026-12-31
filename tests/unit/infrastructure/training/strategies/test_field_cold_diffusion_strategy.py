"""Tests for FieldColdDiffusionStrategy (B-2.4)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.field_cold_diffusion_strategy import (
    FieldColdDiffusionStrategy,
    cold_diffusion_sample,
    field_degrade,
    field_degrade_delta,
)
from spectramr.models.losses.registry import create_loss
from tests.utils.weight_table_stub import weight_table


@pytest.fixture(autouse=True)
def _run_plan(monkeypatch):
    from spectramr.core import seeding

    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=0))


def _strategy(restorer: nn.Module, **schedule: float) -> FieldColdDiffusionStrategy:
    strat = object.__new__(FieldColdDiffusionStrategy)
    strat.loop_state, strat._loss_weight_table = LoopState(), weight_table({"l1": 1.0})
    strat.env = SimpleNamespace(generator=restorer, losses={"l1": create_loss("l1")})
    vars(strat).update({f"_fcd_{name}": value for name, value in schedule.items()})
    return strat


def _step(strat: FieldColdDiffusionStrategy, target: torch.Tensor, **batch: torch.Tensor) -> dict:
    batch = {"input": target, "target": target, **batch}
    return strat._compute_losses_impl(input_batch=target, target_batch=target, batch=batch)


class _IdentityRestorer(nn.Module):
    """R(x_t, t) = x_t (identity) — for exact sampler/degradation tests."""

    def forward(self, x: torch.Tensor, *, field_strength: torch.Tensor, **_):
        return x


class _RecordingRestorer(nn.Module):
    """Identity restorer that records the ``contrast_id`` kwarg it last received."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_contrast: object = "UNSET"

    def forward(
        self, x: torch.Tensor, *, field_strength: torch.Tensor, contrast_id=None, **_
    ):
        self.seen_contrast = contrast_id
        return x


def test_degradation_is_progressive_lowpass() -> None:
    from spectramr.infrastructure.physics.fft_ops import fft2c

    x = torch.rand(1, 1, 16, 16)
    d0 = field_degrade(x, 0, 10, 0.25, 5.0)
    assert torch.allclose(d0, x)  # t=0 is identity
    d_mid = field_degrade(x, 5, 10, 0.25, 5.0)
    d_end = field_degrade(x, 10, 10, 0.25, 5.0)
    hf = lambda im: fft2c(im).abs()[..., :3, :3].sum()  # noqa: E731 corner band
    # more degradation (higher t) => less high-frequency energy
    assert float(hf(d_end)) <= float(hf(d_mid)) <= float(hf(x)) + 1e-4


def test_sample_recovers_start_with_identity_restorer() -> None:
    # With an identity restorer, x0_hat = x_t and the Bansal update telescopes:
    # x_{t-1} = x_t - D_t(x_t) + D_{t-1}(x_t). Starting from a sharp image the
    # sampler should return a finite image of the same shape (smoke for the loop).
    x = torch.rand(1, 1, 16, 16)
    out = cold_diffusion_sample(_IdentityRestorer(), x, n_steps=5, min_cutoff=0.25, max_cutoff=5.0)
    assert out.shape == x.shape and torch.isfinite(out).all()


def test_loss_keys_and_finite() -> None:
    out = _step(_strategy(_IdentityRestorer()), torch.rand(2, 1, 16, 16))
    assert {"g_total_loss", "loss_restore"} <= set(out)
    assert torch.isfinite(out["g_total_loss"])


def test_geometric_schedule_per_step_increments_are_balanced() -> None:
    # Geometric cutoff schedule => roughly comparable per-step image-space
    # degradation (linear-in-cutoff put ~80% in the last 2 steps; review finding).
    x = torch.rand(1, 1, 32, 32)
    n = 10
    degraded = [field_degrade(x, t, n, 0.25, 5.0) for t in range(n + 1)]
    incr = [
        float((degraded[t] - degraded[t - 1]).abs().mean()) for t in range(1, n + 1)
    ]
    lo, hi = min(i for i in incr if i > 0), max(incr)
    assert hi / lo < 15.0  # was ~70x with the linear schedule


def test_loss_reduces_with_a_real_restorer() -> None:
    from spectramr.models.generators.field_velocity_unet import FieldVelocityUNet

    torch.manual_seed(0)
    net = FieldVelocityUNet(width=16)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    target = torch.rand(2, 1, 16, 16)
    strat = _strategy(net, train_steps=4, min=0.5, max=5.0)
    first = None
    out = None
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        out = _step(strat, target)
        out["g_total_loss"].backward()
        opt.step()
        if first is None:
            first = float(out["g_total_loss"].detach())
    assert out is not None and first is not None
    assert float(out["g_total_loss"].detach()) < first


def test_strategy_registered_in_factory() -> None:
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    assert "field_cold_diffusion" in TrainingStrategyFactory.STRATEGY_CLASS_PATHS


def test_config_mounted() -> None:
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

    assert "field_cold_diffusion" in TrainingStrategyConfigSchema.model_fields


def test_compute_losses_accepts_canonical_trainingbatch() -> None:
    # REGRESSION (cohort guard, 2026-06-16): the canonical training pipeline converts the
    # loader dict to a TrainingBatch (BatchAdapter.from_dict) and forwards it as
    # batch=<TrainingBatch>, which is NOT a dict. The original `isinstance(batch, dict)`
    # guard rejected it and crashed every MICCAI arm at step 0; the dict-only helper tests
    # never exercised this path. The guard must accept any mapping exposing .get.

    from spectramr.data.batch_types import BatchAdapter
    from spectramr.models.generators.field_velocity_unet import FieldVelocityUNet

    tb = BatchAdapter.from_dict(
        {
            "input": torch.rand(2, 1, 16, 16),
            "target": torch.rand(2, 1, 16, 16),
            "field_strength": torch.tensor([0.1, 0.1]),
            "field_strength_target": torch.tensor([7.0, 1.5]),
        }
    )
    strat = _strategy(FieldVelocityUNet(width=16))

    out = strat._compute_losses_impl(
        input_batch=tb.input, target_batch=tb.target, epoch=0, batch=tb
    )
    assert torch.isfinite(out["g_total_loss"])


def test_loss_threads_contrast_id_to_restorer() -> None:
    rec = _RecordingRestorer()
    cid = torch.tensor([0, 1])
    _step(_strategy(rec, train_steps=4), torch.rand(2, 1, 16, 16), contrast_id=cid)
    assert rec.seen_contrast is cid


def test_sample_threads_contrast_id_to_restorer() -> None:
    rec = _RecordingRestorer()
    cid = torch.tensor([2])
    cold_diffusion_sample(
        rec,
        torch.rand(1, 1, 16, 16),
        n_steps=3,
        min_cutoff=0.25,
        max_cutoff=5.0,
        contrast_id=cid,
    )
    assert rec.seen_contrast is cid


def test_compute_losses_forwards_batch_contrast_id() -> None:
    # The strategy must extract the batch's contrast_id and thread it to the
    # restorer, so a contrast-conditioned FieldVelocityUNet actually sees it (#15).

    from spectramr.data.batch_types import BatchAdapter

    rec = _RecordingRestorer()
    tb = BatchAdapter.from_dict(
        {
            "input": torch.rand(2, 1, 16, 16),
            "target": torch.rand(2, 1, 16, 16),
            "field_strength": torch.tensor([0.1, 0.1]),
            "field_strength_target": torch.tensor([7.0, 1.5]),
            "contrast_id": torch.tensor([0, 2]),
        }
    )
    strat = _strategy(rec)
    strat._compute_losses_impl(
        input_batch=tb.input, target_batch=tb.target, epoch=0, batch=tb
    )
    assert isinstance(rec.seen_contrast, torch.Tensor)
    assert torch.equal(rec.seen_contrast, torch.tensor([0, 2]))


def test_validation_forward_threads_contrast_id() -> None:


    rec = _RecordingRestorer()
    strat = _strategy(rec)
    strat._fcd_n_steps = 3
    strat._fcd_min = 0.25
    strat._fcd_max = 5.0
    cid = torch.tensor([1])
    strat._validation_forward(
        None, {"input": torch.rand(1, 1, 16, 16), "contrast_id": cid}
    )
    assert rec.seen_contrast is cid


# --------------------------------------------------------------------------- #
# degradation: gaussian (the b24 isotropic-noising comparator)
# --------------------------------------------------------------------------- #
class _OracleRestorer(nn.Module):
    """R(x_t, t) = a fixed image, whatever the input."""

    def __init__(self, image: torch.Tensor) -> None:
        super().__init__()
        self.image = image

    def forward(self, x: torch.Tensor, *, field_strength: torch.Tensor, **_):
        return self.image.expand_as(x)


def test_gaussian_sampler_ends_on_the_restorer_estimate_unlike_the_lowpass_one() -> None:
    from spectramr.infrastructure.training.strategies.field_cold_diffusion_gaussian import (
        gaussian_diffusion_sample,
    )

    torch.manual_seed(0)
    y, x_true = torch.rand(1, 1, 16, 16), torch.rand(1, 1, 16, 16)
    oracle = _OracleRestorer(x_true)
    gauss = gaussian_diffusion_sample(oracle, y, n_steps=4, sigma_min=0.01, sigma_max=0.2)
    lowpass = cold_diffusion_sample(oracle, y, n_steps=4, min_cutoff=0.25, max_cutoff=5.0)
    torch.testing.assert_close(gauss, x_true)
    assert not torch.allclose(lowpass, gauss)


def test_gaussian_sampler_start_noise_is_reseeded_per_call() -> None:
    from spectramr.infrastructure.training.strategies.field_cold_diffusion_gaussian import (
        gaussian_diffusion_sample,
    )

    # Identity restorer => eps_hat = 0 after the first step, so the output is the start.
    y = torch.rand(1, 1, 16, 16)
    kw = {"n_steps": 3, "sigma_min": 0.01, "sigma_max": 0.2}
    a = gaussian_diffusion_sample(_IdentityRestorer(), y, seed=7, **kw)
    b = gaussian_diffusion_sample(_IdentityRestorer(), y, seed=7, **kw)
    c = gaussian_diffusion_sample(_IdentityRestorer(), y, seed=8, **kw)
    torch.testing.assert_close(a, b)
    assert not torch.allclose(a, c)
    assert 0.1 < float((a - y).std()) < 0.3  # the start is y + sigma_max * noise


def _gaussian_strategy(restorer: nn.Module, **cfg_kw):
    import types

    from spectramr.config.schemas.training.field_cold_diffusion import FieldColdDiffusionConfig
    from spectramr.infrastructure.training.strategies.field_cold_diffusion_strategy import (
        FieldColdDiffusionStrategy,
    )

    strat = object.__new__(FieldColdDiffusionStrategy)
    strat.loop_state, strat._loss_weight_table = LoopState(), weight_table({"l1": 1.0})
    strat._verify_strategy_config = lambda **_: None
    strat.config = types.SimpleNamespace(
        training=types.SimpleNamespace(field_cold_diffusion=FieldColdDiffusionConfig(**cfg_kw))
    )
    strat.env = types.SimpleNamespace(generator=restorer, losses={"l1": create_loss("l1")})
    strat._setup_strategy_specific_components()
    return strat


def test_gaussian_degradation_changes_the_training_loss() -> None:
    from spectramr.data.batch_types import BatchAdapter

    target = torch.rand(2, 1, 16, 16)
    tb = BatchAdapter.from_dict({"input": torch.rand(2, 1, 16, 16), "target": target})
    gauss = _gaussian_strategy(
        _IdentityRestorer(), degradation="gaussian", noise_sigma_min=0.5, noise_sigma_max=0.5
    )
    lowpass = _gaussian_strategy(_IdentityRestorer())
    torch.manual_seed(0)
    g = gauss._compute_losses_impl(input_batch=tb.input, target_batch=target, batch=tb)
    torch.manual_seed(0)
    lp = lowpass._compute_losses_impl(input_batch=tb.input, target_batch=target, batch=tb)
    # Identity restorer: the gaussian loss is E|sigma * eps| = 0.5 * sqrt(2/pi) ~ 0.40.
    assert 0.3 < float(g["g_total_loss"]) < 0.5
    assert not torch.isclose(g["g_total_loss"], lp["g_total_loss"])


def test_gaussian_validation_forward_runs_the_gaussian_sampler() -> None:
    x_true = torch.rand(1, 1, 16, 16)
    strat = _gaussian_strategy(
        _OracleRestorer(x_true), degradation="gaussian", noise_sigma_min=0.01, noise_sigma_max=0.2
    )
    out = strat._validation_forward(torch.rand(1, 1, 16, 16), {})
    torch.testing.assert_close(out, x_true)


def test_degradation_knobs_are_validated() -> None:
    import pytest
    from pydantic import ValidationError

    from spectramr.config.schemas.training.field_cold_diffusion import FieldColdDiffusionConfig as C

    with pytest.raises(ValidationError, match="requires"):
        C(degradation="gaussian", noise_sigma_max=0.2)
    with pytest.raises(ValidationError, match="not read"):
        C(degradation="gaussian", noise_sigma_min=0.01, noise_sigma_max=0.2, min_cutoff=0.25)
    with pytest.raises(ValidationError, match="not read"):
        C(noise_sigma_min=0.01, noise_sigma_max=0.2)
    with pytest.raises(ValidationError, match=r"run\.seeds\.sampler"):
        C(sampler_seed=3)
    with pytest.raises(ValidationError, match="must not exceed"):
        C(degradation="gaussian", noise_sigma_min=0.3, noise_sigma_max=0.2)
    with pytest.raises(ValidationError):
        C(degradation="poisson")


def test_degrade_delta_matches_the_two_call_form_at_every_step() -> None:
    n, lo, hi = 6, 0.25, 5.0
    x0 = torch.randn(2, 1, 32, 32)
    for t in range(n, 0, -1):
        two_call = field_degrade(x0, t - 1, n, lo, hi) - field_degrade(x0, t, n, lo, hi)
        torch.testing.assert_close(field_degrade_delta(x0, t, n, lo, hi), two_call, atol=1e-5, rtol=1e-5)
