"""``CRLBMRFPulseDesignStrategy``: the expected-CRLB pulse design of MRF §4.

Validation emits the CRLB objective it declares (#2828) on a fixed prior grid, the
training step projects the design onto the arm's ``mrf`` SAR/slew bound, and the real
arm resolves through the strategy factory and the model registry to a design whose
CRLB falls under optimisation.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.schemas.validation import ValidationConfigSchema
from spectramr.infrastructure.physics.acquisition.mrf_acquisition_manifold import (
    AcquisitionBound,
)
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies import base as strategy_base
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from spectramr.infrastructure.training.strategies.mrf_acquisition_strategies import (
    CRLBMRFPulseDesignStrategy,
)
from spectramr.models.generators.mrf_pulse_design import MRFPulseDesign
from tests.utils.amp_helper_stub import amp_off_helper
from tests.utils.weight_table_stub import declared, weight_table

_ARM = (
    Path(__file__).resolve().parents[5]
    / "experiments/inprogress/mrf_2026/idea_4_crlb_pulse_design.yaml"
)


def _strategy(
    compute: list[str], generator: nn.Module, bound: AcquisitionBound | None = None
) -> CRLBMRFPulseDesignStrategy:
    """A strategy carrying only what its steps read; no environment is built."""
    strategy = object.__new__(CRLBMRFPulseDesignStrategy)
    strategy.env = SimpleNamespace(generator=generator)
    strategy.device = torch.device("cpu")
    strategy.loop_state = LoopState()
    strategy.amp_helper = amp_off_helper()
    strategy.config = SimpleNamespace(
        losses=declared(relative_crlb=1.0),
        validation=ValidationConfigSchema(scoring={"compute": compute, "primary": "crlb_objective"})
    )
    strategy.lambda_beltrami = 1e-3
    strategy.t1_range_ms, strategy.t2_range_ms = (100.0, 3000.0), (20.0, 500.0)
    strategy.prior_samples, strategy.te_ms = 16, 2.0
    strategy.bound = bound or AcquisitionBound(4.0, 200.0)
    strategy._prior_rng = torch.Generator().manual_seed(0)
    return strategy


def _design() -> MRFPulseDesign:
    return MRFPulseDesign(num_tr=12, alpha_init_rad=1.0, tr_init_ms=10.0)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.rand(3, 1, 8), torch.rand(3, 1, 8)


def test_validation_returns_every_declared_emitted_metric() -> None:
    declared = CRLBMRFPulseDesignStrategy.capabilities.emitted_metrics
    strategy = _strategy(["crlb_objective"], _design())
    with torch.no_grad():
        metrics = strategy.validation_step(*_batch(), batch_idx=0)
    assert declared <= metrics.keys()
    assert all(math.isfinite(metrics[k]) for k in declared)


def test_validation_objective_is_the_training_objective_on_the_grid() -> None:
    from spectramr.infrastructure.physics.acquisition.mrf_crlb import log_grid_prior

    generator = _design()
    strategy = _strategy(["crlb_objective"], generator)
    with torch.no_grad():
        metrics = strategy.validation_step(*_batch())
    t1, t2 = log_grid_prior(16, strategy.t1_range_ms, strategy.t2_range_ms)
    with torch.no_grad():
        expected = strategy._crlb_objective(generator.design(), t1, t2)
    assert metrics["crlb_objective"] == pytest.approx(float(expected), rel=1e-5)


def test_generator_mode_is_restored() -> None:
    generator = _design().train()
    with torch.no_grad():
        _strategy(["crlb_objective"], generator).validation_step(*_batch())
    assert generator.training


def test_registry_metrics_still_run_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def fake_registry_step(self, input_batch, target_batch, **kwargs):
        calls.append(1)
        return {"psnr": 1.0}

    monkeypatch.setattr(MetricsMixin, "validation_step", fake_registry_step)
    strategy = _strategy(["psnr", "crlb_objective"], _design())
    with torch.no_grad():
        metrics = strategy.validation_step(*_batch())
    assert calls == [1]
    assert {"psnr", "crlb_objective"} <= metrics.keys()


def test_no_registry_metric_is_scored_on_the_pulse() -> None:
    """The real ``MetricsMixin`` path: an all-emitted list adds nothing (#2839)."""
    strategy = _strategy(["crlb_objective"], _design())
    with torch.no_grad():
        keys = set(strategy.validation_step(*_batch()))
    # val_loss is the owner's objective, written beside the emitted metrics; nothing else.
    assert keys == set(CRLBMRFPulseDesignStrategy.capabilities.emitted_metrics) | {"val_loss"}


def test_unowned_validation_name_raises() -> None:
    strategy = _strategy(["crlb_objective", "not_a_metric"], _design())
    with torch.no_grad(), pytest.raises(ValueError, match="not_a_metric"):
        strategy.validation_step(*_batch())


def test_a_non_pulse_generator_raises() -> None:
    strategy = _strategy(["crlb_objective"], nn.Identity())
    with pytest.raises(ValueError, match="mrf_pulse_design"):
        strategy._compute_losses_impl(torch.rand(2, 8), torch.rand(2, 8), epoch=0)


def test_missing_mrf_bound_raises() -> None:
    with pytest.raises(ValueError, match="sar_max_w_per_kg"):
        CRLBMRFPulseDesignStrategy._resolve_bound(SimpleNamespace(sar_max_w_per_kg=4.0))


def test_a_binding_sar_bound_changes_the_objective() -> None:
    """The bound reaches training: a binding ceiling moves the CRLB, a slack one does not."""
    generator = _design()
    x, y = _batch()
    slack = _strategy(["crlb_objective"], generator, AcquisitionBound(4.0, 200.0))
    same = _strategy(["crlb_objective"], generator, AcquisitionBound(8.0, 400.0))
    tight = _strategy(["crlb_objective"], generator, AcquisitionBound(0.1, 200.0))
    objs = [s._compute_losses_impl(x, y, epoch=0)["crlb_objective"] for s in (slack, same, tight)]
    assert objs[0] == pytest.approx(float(objs[1]))
    assert float(objs[2]) != pytest.approx(float(objs[0]))


def test_arm_resolves_and_its_design_lowers_the_crlb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reachability: YAML -> strategy factory -> model registry -> CRLB falls."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.models.construction.construct import construct_generator

    config = TrainingSettings.from_yaml(str(_ARM))
    strategy_cls = TrainingStrategyFactory().get_strategy_class(config)
    assert strategy_cls is CRLBMRFPulseDesignStrategy
    kwargs = {**config.model.model_kwargs, "n_tr": 24}  # the arm's model, shortened for CPU
    generator = construct_generator(config.model.model_type, **kwargs)
    assert isinstance(generator, MRFPulseDesign)

    def _light_init(self, env, **_):
        self.env, self.config, self.device = env, env.config, torch.device("cpu")
        self.loop_state, self.amp_helper = LoopState(), amp_off_helper()

    monkeypatch.setattr(strategy_base.BaseTrainingStrategy, "__init__", _light_init)
    strategy = strategy_cls(env=SimpleNamespace(generator=generator, config=config))
    assert strategy.bound == AcquisitionBound(4.0, 200.0)
    assert strategy.prior_samples == 64 and strategy.te_ms == 2.0

    opt = torch.optim.Adam(generator.parameters(), lr=2e-2)
    x, y = torch.rand(2, 1, 8), torch.rand(2, 1, 8)
    with torch.no_grad():
        before = strategy.validation_step(x, y)
    for _ in range(25):
        loss = strategy._compute_losses_impl(x, y, epoch=0)["g_total_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        after = strategy.validation_step(x, y)
    assert before["crlb_objective"] == pytest.approx(before["crlb_objective_initial"])
    assert after["crlb_objective"] < before["crlb_objective"]


class _Wrapper(nn.Module):
    """A DDP-shaped wrapper: the design lives under ``.module``."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.module = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


def test_initial_crlb_survives_a_training_wrapper() -> None:
    strategy = _strategy(["crlb_objective"], _Wrapper(_design()))
    with torch.no_grad():
        metrics = strategy.validation_step(*_batch())
    assert math.isfinite(metrics["crlb_objective_initial"])


def test_initial_crlb_without_the_design_generator_raises() -> None:
    class _Pulse(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.rand(x.shape[0], 6, 2) + 0.5

    strategy = _strategy(["crlb_objective"], _Pulse())
    with torch.no_grad(), pytest.raises(TypeError, match="mrf_pulse_design"):
        strategy.validation_step(*_batch())


def test_the_objective_is_a_declared_train_column() -> None:
    keys = object.__new__(CRLBMRFPulseDesignStrategy).declared_metric_keys()
    assert "crlb_objective" in keys
    assert CRLBMRFPulseDesignStrategy.reports_train_metrics is False


def test_te_at_or_above_the_reachable_tr_floor_raises() -> None:
    design = _design()  # tr_init 10 ms, k_max 0.9 -> floor 5.5 ms
    CRLBMRFPulseDesignStrategy._check_te_below_tr(design, 2.0)
    with pytest.raises(ValueError, match="shortest reachable TR"):
        CRLBMRFPulseDesignStrategy._check_te_below_tr(design, 5.5)
    with pytest.raises(TypeError, match="mrf_pulse_design"):
        CRLBMRFPulseDesignStrategy._check_te_below_tr(nn.Identity(), 2.0)


def test_the_pulse_design_depends_on_the_batch_size_only() -> None:
    """Validation calls the design on the unchained input; its content must not matter."""
    design = MRFPulseDesign(num_tr=12, alpha_init_rad=1.0, tr_init_ms=10.0)
    first = design(torch.zeros(3, 2, 8, 8))
    second = design(torch.randn(3, 5, 4, 4))
    assert torch.equal(first, second)
    assert first.shape[0] == 3


def _conformal(fp_len: int):
    from spectramr.infrastructure.training.strategies.mrf_acquisition_strategies import (
        ConformalMRFDictlessReconStrategy,
    )
    from spectramr.models.generators.mrf_models import ConformalFPEmbedding

    model = ConformalFPEmbedding(fingerprint_length=fp_len, embedding_dim=5, hidden=16, num_blocks=1)
    strategy = object.__new__(ConformalMRFDictlessReconStrategy)
    strategy.env = SimpleNamespace(generator=model)
    strategy.lambda_c, strategy.config = 0.0, None
    strategy.loop_state, strategy.device = LoopState(), torch.device("cpu")
    strategy._loss_weight_table = weight_table({"cosine_agreement": 1.0})
    return strategy


@pytest.mark.parametrize("shape", [(4, 1, 32), (4, 1, 32, 1), (4, 32)])
def test_conformal_mrf_guarded_channel_layouts_reach_the_embedding_as_b_by_n(shape) -> None:
    """The base channel guard makes [B, 1, N(, 1)]; the agreement term must still see [B, B] cosines."""
    from spectramr.data.batch_types import BatchAdapter

    batch = BatchAdapter.from_dict({"input": torch.randn(*shape), "target": torch.randn(*shape)})
    strategy = _conformal(32)
    out = strategy._compute_losses_impl(batch.input, batch.target, epoch=0)
    assert out["conformal_mrf_cos_agree"] > 0  # on [B,1,N] the 1x1 cosine is 1 on both sides


def test_conformal_mrf_one_value_per_sample_raises() -> None:
    strategy = _conformal(1)
    with pytest.raises(ValueError, match="identically 1"):
        strategy._compute_losses_impl(torch.randn(4, 1, 1), torch.randn(4, 1, 1), epoch=0)


def test_one_validation_pass_scores_the_design_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MetricsMixin, "validation_step", lambda self, *a, **k: {})
    generator = _design()
    strategy = _strategy(["crlb_objective"], generator)
    runs: list[int] = []
    generator.register_forward_hook(lambda *_: runs.append(1))
    with torch.no_grad():
        strategy.reset_validation_metrics()
        first, second = (strategy.validation_step(*_batch()) for _ in range(2))
        strategy.finalize_validation()
        assert first == second and len(runs) == 1
        for p in generator.parameters():
            p.add_(0.1)
        strategy.reset_validation_metrics()
        moved = strategy.validation_step(*_batch())
        strategy.finalize_validation()
    assert moved["crlb_objective"] != first["crlb_objective"]
    assert moved["crlb_objective_initial"] == first["crlb_objective_initial"]
