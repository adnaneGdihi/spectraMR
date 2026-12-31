"""Unit tests for DisentangledDiffusionStrategy.

Regression coverage for SGV-001: the validation entry point must be named
``validation_step`` (not ``validate_step``) so the training engine actually
dispatches into the full DDPM reverse-sampling path with Bloch DC. When the
method was named ``validate_step`` the engine silently fell through to the
mixin's generic metric-only ``validation_step``, leaving the DDPM sampling
logic permanently unreachable.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from spectramr.config.schemas.training.disentangled_diffusion import DisentangledDiffusionConfigSchema
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.disentangled_diffusion_strategy import (
    DisentangledDiffusionStrategy,
)
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    MetricsMixin,
)


class _Gen(torch.nn.Module):
    n_steps = 4
    out_channels = 1

    def forward(self, x, timesteps=None, **kwargs):
        return torch.zeros_like(x)


def _make_strategy() -> DisentangledDiffusionStrategy:
    """Build the strategy without the heavy base ``__init__``."""
    strategy = object.__new__(DisentangledDiffusionStrategy)
    strategy.device = torch.device("cpu")
    env = MagicMock()
    env.generator = _Gen()
    env.losses = {}
    strategy.env = env
    strategy.config = SimpleNamespace(validation=None)
    loss_computer = MagicMock()
    loss_computer.compute = MagicMock(return_value=MagicMock(total=torch.tensor(0.25)))
    strategy.loss_computer = loss_computer
    strategy.loop_state = LoopState(iteration=0)
    return strategy


def test_validation_step_is_the_public_name():
    """SGV-001: the strategy must expose ``validation_step`` (engine contract).

    The old name ``validate_step`` was never called by the engine, so the
    DDPM-sampling override was dead code. After the rename the strategy's own
    method must override the mixin default — i.e. it must not be the inherited
    ``metrics_mixin.MetricsMixin.validation_step``.
    """
    assert hasattr(DisentangledDiffusionStrategy, "validation_step")
    # Old (broken) name must be gone.
    assert not hasattr(DisentangledDiffusionStrategy, "validate_step")
    # The strategy's own method overrides the generic mixin default.
    assert (
        DisentangledDiffusionStrategy.validation_step
        is not MetricsMixin.validation_step
    )


def test_validation_samples_with_the_registered_model_and_scores_it():
    strategy = _make_strategy()
    batch = {"input": torch.zeros(2, 1, 8, 8), "target": torch.zeros(2, 1, 8, 8)}
    metrics = strategy.validation_step(batch)
    pred = strategy.loss_computer.compute.call_args.kwargs["pred"]
    assert pred.shape == (2, 1, 8, 8)
    assert "val_mse" in metrics
    assert "val_psnr" in metrics


def test_val_mse_is_the_registered_mse_and_val_loss_the_configured_loss():
    strategy = _make_strategy()
    metrics = strategy.validation_step({"input": torch.ones(2, 1, 8, 8)})
    call = vars(strategy)["loss_computer"].compute.call_args.kwargs
    expected = (call["pred"] - call["target"]).pow(2).mean().item()
    assert metrics["val_loss"] == 0.25
    assert abs(metrics["val_mse"] - expected) < 1e-6
    assert metrics["val_mse"] != metrics["val_loss"]


def test_validation_loss_is_weighted_at_the_live_iteration():
    """A loss warmup gates on the iteration, so a defaulted 0 would hold it closed."""
    strategy = _make_strategy()
    strategy.loop_state = LoopState(iteration=1234)
    strategy.validation_step({"input": torch.zeros(2, 1, 8, 8)})
    compute = vars(strategy)["loss_computer"].compute
    assert compute.call_args.kwargs["iteration"] == 1234


def test_validation_sampling_noise_is_fixed_per_batch():
    """Two passes over one batch must draw the same chain noise."""
    strategy = _make_strategy()
    preds = []
    strategy.loss_computer.compute = lambda **kw: (
        preds.append(kw["pred"]) or MagicMock(total=torch.tensor(0.25))
    )
    batch = {"input": torch.zeros(2, 1, 8, 8), "target": torch.zeros(2, 1, 8, 8)}
    torch.manual_seed(1)
    strategy.validation_step(batch, batch_idx=2)
    torch.manual_seed(2)
    strategy.validation_step(batch, batch_idx=2)
    strategy.validation_step(batch, batch_idx=3)
    assert torch.equal(preds[0], preds[1])
    assert not torch.equal(preds[0], preds[2])


def test_bloch_dc_lambda_raises_for_an_image_space_generator():
    import pytest

    strategy = object.__new__(DisentangledDiffusionStrategy)
    strategy.device = torch.device("cpu")
    strategy.config = MagicMock()
    strategy.config.training.disentangled_diffusion = DisentangledDiffusionConfigSchema(
        lambda_bloch_dc=0.1
    )
    with pytest.raises(ValueError, match="tissue maps"):
        DisentangledDiffusionStrategy._setup_strategy_specific_components(strategy)


class _PerfectEps(torch.nn.Module):
    """Predicts the exact eps of x_t = sqrt(ab) x + sqrt(1-ab) eps for one fixed clean image."""

    n_steps = 20
    out_channels = 1

    def __init__(self, clean: torch.Tensor, alphas_cumprod: torch.Tensor) -> None:
        super().__init__()
        self.clean, self.ab, self.calls = clean, alphas_cumprod, 0

    def forward(self, x, timesteps=None, **kwargs):
        self.calls += 1
        ab = self.ab[timesteps].view(-1, 1, 1, 1)
        return (x - ab.sqrt() * self.clean) / (1.0 - ab).sqrt()


def test_validation_denoises_the_input_training_fits_and_honours_the_declared_steps():
    from spectramr.data.batch_types import BatchAdapter

    strategy = _make_strategy()
    _, _, ab = strategy._schedule(_PerfectEps.n_steps)
    x = torch.randn(2, 1, 8, 8)
    gen = _PerfectEps(x, ab)
    strategy.env.generator = gen
    strategy.config = SimpleNamespace(
        validation=SimpleNamespace(sampling=SimpleNamespace(steps=3))
    )
    seen = {}
    strategy.loss_computer.compute = lambda **kw: (
        seen.update(kw) or MagicMock(total=torch.tensor(0.0))
    )
    other = torch.randn(2, 1, 8, 8)
    batch = BatchAdapter.from_dict({"input": x, "target": other})
    strategy.validation_step(batch, batch_idx=0)
    assert gen.calls == 3
    torch.testing.assert_close(seen["pred"], x, atol=1e-3, rtol=1e-3)
    assert torch.equal(seen["target"], x)


def test_omitted_block_defaults_the_weights():
    strategy = object.__new__(DisentangledDiffusionStrategy)
    strategy.device = torch.device("cpu")
    strategy.config = MagicMock()
    strategy.config.training.disentangled_diffusion = None
    DisentangledDiffusionStrategy._setup_strategy_specific_components(strategy)
    assert (strategy._lambda_bloch_dc, strategy._lambda_noise) == (0.0, 1.0)


def _setup_noise_criterion(monkeypatch, block):
    from spectramr.infrastructure.training.strategies import (
        disentangled_diffusion_strategy as mod,
    )

    monkeypatch.setattr(mod.BaseTrainingStrategy, "_setup_strategy_specific_components", lambda s: None)
    monkeypatch.setattr(mod, "UnifiedReconstructionLossComputer", lambda **kw: None)
    s = object.__new__(DisentangledDiffusionStrategy)
    s.device = torch.device("cpu")
    s.config = SimpleNamespace(training=SimpleNamespace(disentangled_diffusion=block))
    s._setup_strategy_specific_components()
    return s._noise_criterion


def test_noise_reduction_reaches_the_built_criterion(monkeypatch):
    a, b = torch.zeros(2, 3), torch.ones(2, 3)
    default = _setup_noise_criterion(monkeypatch, None)
    assert default.reduction == "mean" and default(a, b).item() == 1.0
    summed = _setup_noise_criterion(
        monkeypatch, DisentangledDiffusionConfigSchema(noise_reduction="sum")
    )
    assert summed.reduction == "sum" and summed(a, b).item() == 6.0
