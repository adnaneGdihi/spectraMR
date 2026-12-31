"""Reflow: couplings drawn from the model's own ODE straighten the flow it trains next."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from pydantic import ValidationError

from spectramr.config.schemas.training.rectified_flow import RectifiedFlowConfig
from spectramr.infrastructure.training.builders.optimization_builder import OptimizationBuilder
from spectramr.infrastructure.training.strategies.flow_matching_strategy import FlowMatchingStrategy
from spectramr.infrastructure.training.strategies.rectified_flow_strategy import (
    RectifiedFlowStrategy,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from tests.unit.infrastructure.training.strategies.test_flow_matching_strategy import (
    mock_fm_config as _flow_matching_config,
)
from tests.utils.mock_environment import create_mock_training_env
from tests.utils.weight_table_stub import declare


class _Velocity2D(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3, 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, 2),
        )
        self.calls = 0

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.net(torch.cat([x, t.view(-1, 1)], dim=1))


@pytest.fixture
def fm_config():
    return _flow_matching_config._get_wrapped_function()()


@pytest.fixture(autouse=True)
def _mock_resolve_service():
    with patch("spectramr.infrastructure.di.di_container.resolve_service") as mock_resolve:
        mock_resolve.return_value = MagicMock()
        yield mock_resolve


def _strategy(fm_config, **knobs: int):
    torch.manual_seed(0)
    gen = _Velocity2D()
    opt = OptimizationBuilder.create_single_optimizer(
        gen.parameters(), learning_rate=3e-3, optimizer_type="adam"
    )
    fm_config.training.rectified_flow = RectifiedFlowConfig(**knobs)
    env = create_mock_training_env(
        config=fm_config, device="cpu", generator=gen, opt_g=opt, model_type="flow_matching"
    )
    return declare(RectifiedFlowStrategy(env=env), velocity_matching=1.0), gen, opt


def _data(n: int) -> torch.Tensor:
    side = torch.randint(0, 2, (n, 1)).float() * 4 - 2
    return torch.cat([side, torch.zeros(n, 1)], dim=1) + 0.15 * torch.randn(n, 2)


def _train(strategy, opt, epoch: int, steps: int = 400) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for _ in range(steps):
        opt.zero_grad()
        out = strategy._compute_losses_impl(target_batch=_data(256), epoch=epoch)
        out["g_total_loss"].backward()
        opt.step()
    return out


def test_a_reflow_round_straightens_the_flow_trained_on_its_couplings(fm_config) -> None:
    strategy, _, opt = _strategy(
        fm_config,
        reflow_rounds=2,
        coupling_pairs=512,
        ode_steps=20,
        reflow_start_epoch=1,
        reflow_round_epochs=1,
    )
    base = _train(strategy, opt, epoch=0)
    assert "loss_reflow_path_ratio" not in base  # the base phase uses the data coupling

    r1 = _train(strategy, opt, epoch=1)["loss_reflow_path_ratio"]  # couplings of the base model
    r2 = _train(strategy, opt, epoch=2)["loss_reflow_path_ratio"]  # couplings of the reflowed model
    assert r1 > 1.05  # independent noise-to-data coupling bends the base flow
    assert r2 < r1


def test_the_couplings_are_the_models_own_ode_and_the_knobs_reach_them(fm_config) -> None:
    strategy, gen, opt = _strategy(
        fm_config,
        reflow_rounds=1,
        coupling_pairs=300,
        ode_steps=7,
        reflow_start_epoch=1,
        reflow_round_epochs=1,
    )
    _train(strategy, opt, epoch=0, steps=50)
    gen.calls = 0
    strategy._compute_losses_impl(target_batch=_data(128), epoch=1)
    x0s, x1s = strategy._couplings
    assert x0s.shape == (300, 2) and x1s.shape == (300, 2)  # coupling_pairs
    assert gen.calls == 3 * 7 + 1  # ode_steps per 128-pair chunk, plus the loss forward
    redo = strategy.sample(lambda x, t: gen(x, t), x0s, n_steps=7)
    assert torch.allclose(x1s, redo, atol=1e-5)


def test_the_round_schedule_follows_the_declared_epochs(fm_config) -> None:
    strategy, _, _ = _strategy(
        fm_config, reflow_rounds=2, reflow_start_epoch=3, reflow_round_epochs=2
    )
    assert [strategy._reflow_round(e) for e in range(9)] == [0, 0, 0, 1, 1, 2, 2, 2, 2]


def test_zero_rounds_is_plain_flow_matching(fm_config) -> None:
    strategy, _, _ = _strategy(fm_config, reflow_rounds=0)
    assert strategy._reflow_round(100) == 0
    assert isinstance(strategy, FlowMatchingStrategy)


def test_an_unknown_or_illegal_knob_raises() -> None:
    with pytest.raises(ValidationError):
        RectifiedFlowConfig(reflow_iterations=2)
    with pytest.raises(ValidationError):
        RectifiedFlowConfig(ode_steps=0)


def test_the_factory_resolves_the_key() -> None:
    cfg = SimpleNamespace(
        training=SimpleNamespace(strategy_class="rectified_flow", training_mode=None)
    )
    assert TrainingStrategyFactory().get_strategy_class(cfg) is RectifiedFlowStrategy
