"""Unit tests for SpectraTestTimeAdaptationStrategy (plan §D).

Verifies the load-bearing TTA behaviours:
  * the backbone is frozen, leaving only norm/adapter params trainable;
  * the self-supervised k-space-consistency step returns a scalar ``g_total_loss``;
  * gradients flow ONLY through the adaptable params (zero through the backbone) —
    this is what bounds the adaptation memory footprint.

Construction follows the repo convention of patching the DI
``resolve_service`` so ``BaseTrainingStrategy.__init__`` does not need a live
container (see tests/strategies/test_strategy_data_leak.py).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from tests.utils.weight_table_stub import declare

_DI = "spectramr.infrastructure.di.di_container.resolve_service"


class _TinyBackbone(nn.Module):
    """conv (backbone) → InstanceNorm (adaptable) → 1x1 'adapter' (adaptable)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.norm = nn.InstanceNorm2d(4, affine=True)
        self.adapter = nn.Conv2d(4, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.norm(self.conv(x)))


class _EnvStub:
    """Minimal duck-typed TrainingEnvironment: device / config / models + .generator."""

    def __init__(self, gen: nn.Module, config: object | None = None) -> None:
        self.device = torch.device("cpu")
        self.config = config
        self.models = {"generator": gen}
        self.discriminator = None  # TTA is generator-only

    @property
    def generator(self) -> nn.Module:
        return self.models["generator"]


def _make_config() -> MagicMock:
    """Minimal config the base __init__ reads (config.optimization.*)."""
    cfg = MagicMock()
    cfg.optimization.gradient.clip.enabled = False
    cfg.optimization.gradient.activation_offload = "none"
    # mixed_precision.py validates amp_dtype; a bare MagicMock fails it
    cfg.optimization.precision.dtype = "float32"
    cfg.optimization.gradient.clip.value = 1.0
    # A real config always carries the schema default; without it the auto-mock
    # value fails StandardOptimizerStepper's raise-on-unknown validation.
    cfg.optimization.gradient.clip.method = "norm"
    from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig

    cfg.training.spectra_tta = SpectraTTAConfig()
    cfg.model.model_domain = "image"
    cfg.model.input_type = "image"
    cfg.adapters = None
    return cfg


def _make_strategy(gen: nn.Module, config: object | None = None):
    from spectramr.infrastructure.training.strategies.spectra_tta_strategy import (
        SpectraTestTimeAdaptationStrategy,
    )

    if config is None:
        config = _make_config()
    with patch(_DI, return_value=MagicMock()):
        strat = SpectraTestTimeAdaptationStrategy(env=_EnvStub(gen, config))
    return declare(strat, kspace_consistency_tta=1.0)


def _measurement(tgt: torch.Tensor) -> dict:
    from spectramr.infrastructure.physics.fft_ops import fft2c

    return {"kspace": fft2c(tgt.to(torch.complex64)), "mask": torch.ones_like(tgt)}


def test_backbone_is_frozen_adapter_trainable() -> None:
    gen = _TinyBackbone()
    strat = _make_strategy(gen)
    acct = strat.apply_backbone_freeze()
    # conv weight+bias frozen (2); norm + adapter weight+bias trainable (4)
    assert acct["frozen"] == 2
    assert acct["trainable"] == 4
    assert gen.conv.weight.requires_grad is False
    assert gen.norm.weight.requires_grad is True
    assert gen.adapter.weight.requires_grad is True


def test_compute_losses_returns_scalar_g_total() -> None:
    gen = _TinyBackbone()
    strat = _make_strategy(gen)
    x = torch.randn(1, 1, 16, 16)
    tgt = torch.randn(1, 1, 16, 16)
    losses = strat._compute_losses_impl(x, tgt, epoch=0, **_measurement(tgt))
    assert "g_total_loss" in losses
    assert "kspace_consistency_tta" in losses
    g = losses["g_total_loss"]
    assert g.ndim == 0
    assert torch.isfinite(g)


def test_gradient_flows_only_through_adapter() -> None:
    """The bounded-memory guarantee: no gradient on the frozen backbone."""
    gen = _TinyBackbone()
    strat = _make_strategy(gen)
    strat.apply_backbone_freeze()
    x = torch.randn(1, 1, 16, 16)
    tgt = torch.randn(1, 1, 16, 16)
    losses = strat._compute_losses_impl(x, tgt, epoch=0, **_measurement(tgt))
    losses["g_total_loss"].backward()
    assert gen.conv.weight.grad is None  # frozen backbone — no grad
    assert gen.norm.weight.grad is not None  # adaptable
    assert gen.adapter.weight.grad is not None  # adaptable
    assert gen.adapter.weight.grad.abs().sum() > 0


def test_adapter_parameters_are_the_trainable_set() -> None:
    gen = _TinyBackbone()
    strat = _make_strategy(gen)
    strat.apply_backbone_freeze()
    adapter_ids = {id(p) for p in strat.adapter_parameters()}
    trainable_ids = {id(p) for p in gen.parameters() if p.requires_grad}
    assert adapter_ids == trainable_ids
    assert len(adapter_ids) == 4  # norm w/b + adapter w/b


def test_validation_feeds_the_model_the_chained_input() -> None:
    """Training runs pre_model before the generator; validation handed it the raw image."""
    from spectramr.infrastructure.training.strategies.spectra_tta_strategy import (
        SpectraTestTimeAdaptationStrategy,
    )

    seen = []

    class _Spy(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen.append(x)
            return x

    strat = _make_strategy(_Spy())
    strat.adapter_chains = {"pre_model": [lambda x: x + 1.0]}
    strat._unpack_batch = lambda batch: batch
    x = torch.zeros(1, 1, 8, 8)
    strat.validation_step((x, x.clone()))
    torch.testing.assert_close(seen[0], x + 1.0)
    assert SpectraTestTimeAdaptationStrategy.converts_loader_target(object())


def test_missing_measured_kspace_or_mask_raises_instead_of_going_supervised() -> None:
    import pytest

    strat = _make_strategy(_TinyBackbone())
    x = torch.randn(1, 1, 16, 16)
    with pytest.raises(ValueError, match="measured_kspace"):
        strat._compute_losses_impl(x, torch.randn(1, 1, 16, 16), epoch=0)


def test_measured_kspace_and_mask_are_read_from_a_training_batch() -> None:
    from spectramr.data.batch_types import BatchAdapter

    strat = _make_strategy(_TinyBackbone())
    x = torch.randn(1, 1, 16, 16)
    tgt = torch.randn(1, 1, 16, 16)
    meas = _measurement(tgt)
    batch = BatchAdapter.from_dict(
        {"input": x, "target": tgt, "mask": meas["mask"], "measured_kspace": meas["kspace"]}
    )
    losses = strat._compute_losses_impl(x, tgt, epoch=0, batch=batch)
    assert torch.isfinite(losses["g_total_loss"])


def test_missing_spectra_tta_block_is_refused_naming_it() -> None:
    import pytest

    cfg = _make_config()
    cfg.training.spectra_tta = None
    with pytest.raises(ValueError, match=r"training\.spectra_tta"):
        _make_strategy(_TinyBackbone(), cfg)


def test_typed_spectra_tta_block_is_read_directly() -> None:
    from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig

    cfg = _make_config()
    cfg.training.spectra_tta = SpectraTTAConfig(lambda_consistency=3.0, freeze_backbone=False)
    strat = _make_strategy(_TinyBackbone(), cfg)
    assert strat.lambda_consistency == 3.0
    assert strat.freeze_backbone is False


def _ssdu_strategy(max_iterations: int | None = 5, input_type: str = "image"):
    from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig

    cfg = MagicMock()
    cfg.training.spectra_tta = SpectraTTAConfig(objective="ssdu_holdout")
    cfg.training.max_iterations = max_iterations
    cfg.model.input_type = input_type
    cfg.optimization.gradient.clip.enabled = False
    cfg.optimization.gradient.activation_offload = "none"
    cfg.optimization.precision.dtype = "float32"
    cfg.model.model_domain = "image"
    cfg.adapters = None
    from spectramr.infrastructure.training.strategies.spectra_tta_strategy import (
        SpectraTestTimeAdaptationStrategy,
    )

    gen = nn.Sequential()
    gen.adapter = nn.Conv2d(2, 2, 1)
    gen.norm = nn.InstanceNorm2d(2, affine=True)
    env = _EnvStub(gen, cfg)
    with patch(_DI, return_value=MagicMock()):
        strat = SpectraTestTimeAdaptationStrategy(env=env)
    return declare(strat, multi_mask_ssdu=1.0), gen


def test_ssdu_holdout_objective_trains_a_nonzero_loss_with_no_gradient_on_gamma() -> None:
    from spectramr.infrastructure.optimization.tto.weight_objectives import draw_early_stop_set

    strat, _ = _ssdu_strategy()
    omega = (torch.rand(2, 1, 8, 8, generator=torch.Generator().manual_seed(0)) > 0.4).float()
    measured = torch.randn(2, 1, 8, 8, dtype=torch.complex64).requires_grad_(True)
    out = strat._compute_losses_impl(
        torch.zeros(2, 2, 8, 8), torch.zeros(2, 1, 8, 8), 0, kspace=measured, mask=omega
    )
    assert set(out) == {"ssdu_holdout_tta", "g_total_loss"}
    assert float(out["g_total_loss"].detach()) > 0
    out["g_total_loss"].backward()
    gamma = draw_early_stop_set(omega, strat.objective._config.holdout_fraction, 0).bool()
    assert measured.grad.abs()[gamma].sum() == 0


def test_ssdu_holdout_refuses_a_missing_step_budget_and_a_kspace_input_model() -> None:
    import pytest

    from spectramr.infrastructure.optimization.tto.weight_objectives import StepBudgetMissingError

    with pytest.raises(StepBudgetMissingError):
        _ssdu_strategy(max_iterations=None)
    with pytest.raises(ValueError, match="input_type"):
        _ssdu_strategy(input_type="kspace")


def _norm_stats_strategy(model: nn.Module, max_iterations: int | None = 3):
    from spectramr.config.schemas.training.spectra_tta import SpectraTTAConfig
    from spectramr.infrastructure.training.strategies.spectra_tta_strategy import (
        SpectraTestTimeAdaptationStrategy,
    )

    cfg = _make_config()
    cfg.training.spectra_tta = SpectraTTAConfig(objective="norm_stats_adapt")
    cfg.training.max_iterations = max_iterations
    cfg.model.in_channels = cfg.model.out_channels = 1
    env = _EnvStub(model, cfg)
    with patch(_DI, return_value=MagicMock()):
        strat = SpectraTestTimeAdaptationStrategy(env=env)
    env.opt_g = torch.optim.Adam(model.parameters(), lr=1e-2)
    return strat, env


def test_norm_stats_adapt_runs_through_train_step_and_moves_only_the_running_statistics() -> None:
    gen = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.BatchNorm2d(2), nn.Conv2d(2, 1, 1))
    strat, env = _norm_stats_strategy(gen)
    weights = {k: v.clone() for k, v in gen.named_parameters()}
    stats = {k: v.clone() for k, v in gen.named_buffers()}
    for i in range(3):
        x = torch.randn(2, 1, 8, 8, generator=torch.Generator().manual_seed(i)) + 3.0
        tgt = torch.randn(2, 1, 8, 8)
        assert strat.train_step(_measurement(tgt), 0, input_batch=x, target_batch=tgt, **_measurement(tgt)) == []
    assert all(torch.equal(weights[k], v) for k, v in gen.named_parameters())
    assert not any(p.requires_grad for p in gen.parameters())
    assert not torch.equal(stats["1.running_mean"], gen[1].running_mean)
    assert not torch.equal(stats["1.running_var"], gen[1].running_var)
    assert env.opt_g.state == {}
    assert strat.objective.report().n_batches == 3


def test_norm_stats_adapt_refuses_an_instance_norm_only_model_and_a_missing_step_budget() -> None:
    import pytest

    from spectramr.infrastructure.optimization.norm_statistics import (
        NormStatisticsNotApplicableError,
    )
    from spectramr.infrastructure.optimization.tto.weight_objectives import StepBudgetMissingError

    with pytest.raises(NormStatisticsNotApplicableError) as caught:
        _norm_stats_strategy(_TinyBackbone())
    assert caught.value.report.applicable is False
    bn = nn.Sequential(nn.Conv2d(1, 1, 1), nn.BatchNorm2d(1))
    with pytest.raises(StepBudgetMissingError):
        _norm_stats_strategy(bn, max_iterations=None)


def test_train_step_takes_the_canonical_step_arguments() -> None:
    import inspect

    from spectramr.infrastructure.training.strategies.spectra_tta_strategy import (
        SpectraTestTimeAdaptationStrategy,
    )

    params = list(inspect.signature(SpectraTestTimeAdaptationStrategy.train_step).parameters)
    assert params[:5] == ["self", "batch", "epoch", "input_batch", "target_batch"]


def test_the_consistency_loss_is_built_once_with_the_configured_weight() -> None:
    from spectramr.infrastructure.training.strategies import spectra_tta_strategy as module

    with patch.object(module, "create_loss", wraps=module.create_loss) as create:
        strat = _make_strategy(_TinyBackbone())
    create.assert_called_once_with("kspace_consistency_tta", weight=strat.lambda_consistency)
