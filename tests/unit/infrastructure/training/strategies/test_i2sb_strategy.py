"""Plain I2SB and its Bloch-manifold variant share one velocity-loss owner."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from spectramr.infrastructure.training.strategies.i2sb_strategy import I2SBStrategy
from spectramr.infrastructure.training.strategies.schrodinger_bridge_strategy import (
    BlochSchrodingerBridgeStrategy,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from tests.unit.infrastructure.training.strategies.test_schrodinger_bridge_strategy import (
    _batch,
    _bridge_bare,
    _make_env,
    _step,
)
from tests.utils.weight_table_stub import declare


@pytest.fixture(autouse=True)
def _mock_resolve_service():
    with patch("spectramr.infrastructure.di.di_container.resolve_service") as mock_resolve:
        mock_resolve.return_value = MagicMock()
        yield mock_resolve


def _losses(cls: type, **kwargs: float) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    env, gen = _make_env()
    with torch.no_grad():
        for p in gen.parameters():
            p.copy_(torch.linspace(-0.05, 0.05, p.numel()).view_as(p))
    strat = declare(cls(env=env, **kwargs), velocity_matching=1.0)
    torch.manual_seed(1)
    raw = _batch()
    torch.manual_seed(2)
    return strat._compute_losses_impl(**_step(raw))


def test_bloch_loss_is_pinned_on_a_fixed_batch() -> None:
    """The velocity values predate the split of plain I2SB; the manifold term reads the
    noise-free endpoint ``x0 + pred - sigma_dot * z``.
    """
    off = _losses(BlochSchrodingerBridgeStrategy, lambda_bloch=0.0)
    on = _losses(BlochSchrodingerBridgeStrategy, lambda_bloch=0.5)
    assert off["g_total_loss"].item() == pytest.approx(125917.3046875, rel=1e-5)
    assert off["loss_bloch_manifold"].item() == 0.0
    assert on["loss_sb_velocity"].item() == pytest.approx(125917.3046875, rel=1e-5)
    assert on["loss_bloch_manifold"].item() == pytest.approx(94390.7265625, rel=1e-5)
    assert on["g_total_loss"].item() == pytest.approx(173112.671875, rel=1e-5)


def test_manifold_term_sees_the_target_at_the_exact_velocity() -> None:
    """A generator that returns the true velocity must hand the penalty ``x1`` itself."""
    env, _ = _make_env()
    strat = BlochSchrodingerBridgeStrategy(env=env, lambda_bloch=0.5)
    declare(strat, velocity_matching=1.0)
    raw = _batch()
    x1 = raw["target"]
    draws: list[torch.Tensor] = []
    real_randn_like = torch.randn_like

    def record(x: torch.Tensor) -> torch.Tensor:
        draws.append(real_randn_like(x))
        return draws[-1]

    def exact(i_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1, 1, 1)
        z = draws[-1]
        x0 = (i_t - t * x1 - strat._sigma(t) * z) / (1 - t)
        return (x1 - x0) + strat._sigma_dot(t) * z

    seen: list[torch.Tensor] = []
    strat._bloch_manifold_penalty = lambda x1_hat: seen.append(x1_hat) or x1_hat.new_zeros(())  # ty: ignore[invalid-assignment]
    strat.env.generator = exact  # ty: ignore[invalid-assignment]
    strat._generator_accepts_time = lambda gen: True
    with patch("torch.randn_like", record), patch("torch.rand", lambda b, **k: torch.full((b,), 0.3)):
        strat._compute_losses_impl(**_step(raw))
    assert torch.allclose(seen[0], x1, rtol=1e-4)


def test_factory_resolves_the_two_keys_to_different_classes() -> None:
    def resolve(key: str) -> type:
        cfg = SimpleNamespace(training=SimpleNamespace(strategy_class=key, training_mode=None))
        return TrainingStrategyFactory().get_strategy_class(cfg)

    assert resolve("i2sb") is I2SBStrategy
    assert resolve("bloch_schrodinger_bridge") is BlochSchrodingerBridgeStrategy


def test_plain_i2sb_loss_equals_the_bloch_variant_at_zero_lambda() -> None:
    plain = _losses(I2SBStrategy)
    bloch = _losses(BlochSchrodingerBridgeStrategy, lambda_bloch=0.0)
    assert plain["g_total_loss"].item() == pytest.approx(bloch["g_total_loss"].item(), rel=1e-6)
    assert "loss_bloch_manifold" not in plain


def test_plain_i2sb_refuses_a_bloch_knob() -> None:
    env, _ = _make_env()
    with pytest.raises(ValueError, match="lambda_bloch"):
        I2SBStrategy(env=env, lambda_bloch=0.1)


def test_plain_i2sb_refuses_the_bloch_block() -> None:
    env, _ = _make_env()
    env.config.training.schrodinger_bridge = SimpleNamespace(
        lambda_bloch=0.0, bloch_cache_resolution=16
    )
    with pytest.raises(ValueError, match="schrodinger_bridge"):
        I2SBStrategy(env=env)


def test_it_declares_its_own_loss_ownership() -> None:
    assert I2SBStrategy.__dict__["folds_image_losses"] is True
    assert I2SBStrategy.__dict__["inline_losses"] == frozenset()


def test_a_declared_image_loss_vanishes_at_the_exact_velocity(monkeypatch) -> None:
    """The velocity target and the endpoint loss must agree on their optimum."""
    x0, x1, z = (torch.randn(4, 1, 8, 8) for _ in range(3))
    monkeypatch.setattr(torch, "randn_like", lambda _x: z)
    strat = _bridge_bare(1.0, {"l1": lambda pred, target: (pred - target).abs().mean()})
    del strat._sigma, strat._sigma_dot  # the real schedule, not the helper's zeros

    def exact_velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (x1 - x0) + strat._sigma_dot(t.view(-1, 1, 1, 1)) * z

    strat.env.generator = exact_velocity  # ty: ignore[invalid-assignment]
    out = strat._compute_losses_impl(**_step({"source": x0, "target": x1}))
    assert out["loss_sb_velocity"].item() == pytest.approx(0.0, abs=1e-9)
    assert out["loss_l1"].item() == pytest.approx(0.0, abs=1e-4)


def test_the_manifold_term_reads_the_target_at_the_exact_velocity(monkeypatch) -> None:
    """The penalty must judge the x1 estimate, not that estimate plus the bridge noise."""
    x0, x1, z = (torch.randn(2, 3, 8, 8) for _ in range(3))
    monkeypatch.setattr(torch, "randn_like", lambda _x: z)
    strat = _bridge_bare(1.0, {})
    del strat._sigma, strat._sigma_dot  # the real schedule, not the helper's zeros
    strat.env.generator = lambda x, t: (x1 - x0) + strat._sigma_dot(t.view(-1, 1, 1, 1)) * z  # ty: ignore[invalid-assignment]
    seen: list[torch.Tensor] = []
    strat.lambda_bloch = 1.0
    monkeypatch.setattr(
        strat, "_bloch_manifold_penalty", lambda x1_hat: seen.append(x1_hat) or x1_hat.new_zeros(())
    )
    strat._compute_losses_impl(**_step({"source": x0, "target": x1}))
    torch.testing.assert_close(seen[0], x1, atol=1e-4, rtol=1e-4)
