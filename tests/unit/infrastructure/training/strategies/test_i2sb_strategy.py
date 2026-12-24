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
    _make_env,
    _step,
)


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
    strat = cls(env=env, **kwargs)
    torch.manual_seed(1)
    raw = _batch()
    torch.manual_seed(2)
    return strat._compute_losses_impl(**_step(raw))


def test_bloch_loss_is_pinned_on_a_fixed_batch() -> None:
    """Characterization taken before the refactor that split out plain I2SB."""
    off = _losses(BlochSchrodingerBridgeStrategy, lambda_bloch=0.0)
    on = _losses(BlochSchrodingerBridgeStrategy, lambda_bloch=0.5)
    assert off["loss_total"].item() == pytest.approx(125917.3046875, rel=1e-5)
    assert off["loss_bloch_manifold"].item() == 0.0
    assert on["loss_sb_velocity"].item() == pytest.approx(125917.3046875, rel=1e-5)
    assert on["loss_bloch_manifold"].item() == pytest.approx(94386.171875, rel=1e-5)
    assert on["loss_total"].item() == pytest.approx(173110.390625, rel=1e-5)


def test_factory_resolves_the_two_keys_to_different_classes() -> None:
    def resolve(key: str) -> type:
        cfg = SimpleNamespace(training=SimpleNamespace(strategy_class=key, training_mode=None))
        return TrainingStrategyFactory().get_strategy_class(cfg)

    assert resolve("i2sb") is I2SBStrategy
    assert resolve("bloch_schrodinger_bridge") is BlochSchrodingerBridgeStrategy


def test_plain_i2sb_loss_equals_the_bloch_variant_at_zero_lambda() -> None:
    plain = _losses(I2SBStrategy)
    bloch = _losses(BlochSchrodingerBridgeStrategy, lambda_bloch=0.0)
    assert plain["loss_total"].item() == pytest.approx(bloch["loss_total"].item(), rel=1e-6)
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
