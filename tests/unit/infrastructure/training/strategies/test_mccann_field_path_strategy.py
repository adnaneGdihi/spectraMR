"""Tests for McCannFieldPathStrategy (B-3.9)."""

from __future__ import annotations

import types

import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.mccann_field_path_strategy import (
    McCannFieldPathStrategy,
)
from spectramr.models.generators.mccann_geodesic_icnn import McCannGeodesicICNN
from tests.unit.infrastructure.training.strategies._inline_step import inline_step, inline_strategy


def _net() -> McCannGeodesicICNN:
    return McCannGeodesicICNN(hidden_channels=16, num_layers=3)


def _strategy(model) -> McCannFieldPathStrategy:
    return inline_strategy(McCannFieldPathStrategy, model, {"l1": 1.0})


def _batch() -> dict:
    return {
        "input": torch.rand(2, 1, 16, 16),
        "target": torch.rand(2, 1, 16, 16),
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([7.0, 3.0]),
    }


def test_loss_keys_and_finite() -> None:
    out = inline_step(_strategy(_net()), _batch())
    assert {"g_total_loss", "loss_l1"} <= set(out)
    assert torch.isfinite(out["g_total_loss"])


def test_loss_reduces() -> None:
    torch.manual_seed(0)
    m = _net()
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    batch = _batch()
    first = None
    out = None
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        out = inline_step(_strategy(m), batch)
        out["g_total_loss"].backward()
        opt.step()
        if first is None:
            first = float(out["g_total_loss"].detach())
    assert out is not None and first is not None
    assert float(out["g_total_loss"].detach()) < first


def test_compute_losses_accepts_canonical_trainingbatch() -> None:
    from spectramr.data.batch_types import BatchAdapter

    tb = BatchAdapter.from_dict(_batch())
    out = _strategy(_net())._compute_losses_impl(
        input_batch=tb.input, target_batch=tb.target, epoch=0, batch=tb
    )
    assert torch.isfinite(out["g_total_loss"])


def test_validation_forward_clamps_and_uses_both_fields() -> None:
    m = _net().eval()
    with torch.no_grad():
        m.icnn.map_scale_raw.fill_(3.0)
        for p in m.icnn.z_raw:
            p.normal_(0.0, 2.0)
    strat = object.__new__(McCannFieldPathStrategy)
    strat.loop_state = LoopState()
    strat.env = types.SimpleNamespace(generator=m)
    pred = strat._validation_forward(
        torch.rand(2, 1, 16, 16),
        {"field_strength": torch.tensor([0.1, 1.5]), "field_strength_target": torch.tensor([7.0, 3.0])},
    ).detach()
    assert float(pred.min()) >= 0.0 and float(pred.max()) <= 1.0


def test_validation_forward_raises_without_both_fields() -> None:
    import pytest

    strat = object.__new__(McCannFieldPathStrategy)
    strat.loop_state = LoopState()
    strat.env = types.SimpleNamespace(generator=_net())
    with pytest.raises(ValueError, match="field_strength"):
        strat._validation_forward(
            torch.rand(1, 1, 16, 16), {"field_strength": torch.tensor([0.1])}  # missing target
        )


def test_strategy_registered_and_config_mounted() -> None:
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    assert "mccann_field_path" in TrainingStrategyFactory.STRATEGY_CLASS_PATHS
    assert "mccann_field_path" in TrainingStrategyConfigSchema.model_fields
