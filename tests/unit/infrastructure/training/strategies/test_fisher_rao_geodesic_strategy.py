"""Tests for FisherRaoGeodesicStrategy (B-3.4)."""

from __future__ import annotations

import types

import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.fisher_rao_geodesic_strategy import (
    FisherRaoGeodesicStrategy,
)
from spectramr.models.generators.fisher_rao_geodesic_net import FisherRaoGeodesicNet
from tests.unit.infrastructure.training.strategies._inline_step import (
    inline_step,
    inline_strategy,
)
from tests.utils.weight_table_stub import weight_table


def _net() -> FisherRaoGeodesicNet:
    return FisherRaoGeodesicNet(width=24, num_blocks=2)


def _batch() -> dict:
    return {
        "input": torch.rand(2, 1, 16, 16),
        "target": torch.rand(2, 1, 16, 16),
        "field_strength": torch.tensor([0.1, 1.5]),
        "field_strength_target": torch.tensor([7.0, 3.0]),
    }


def _losses(model, batch: dict, l1_weight: float = 1.0) -> dict:
    strategy = inline_strategy(FisherRaoGeodesicStrategy, model, {"l1": l1_weight})
    return inline_step(strategy, batch)


def test_loss_keys_and_finite() -> None:
    out = _losses(_net(), _batch())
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
        out = _losses(m, batch)
        out["g_total_loss"].backward()
        opt.step()
        if first is None:
            first = float(out["g_total_loss"].detach())
    assert out is not None and first is not None
    assert float(out["g_total_loss"].detach()) < first


def test_compute_losses_accepts_canonical_trainingbatch() -> None:
    from spectramr.data.batch_types import BatchAdapter

    tb = BatchAdapter.from_dict(_batch())
    strat = object.__new__(FisherRaoGeodesicStrategy)
    strat.loop_state = LoopState()
    strat.env = types.SimpleNamespace(generator=_net())
    strat._loss_weight_table = weight_table({"l1": 1.0})
    out = strat._compute_losses_impl(
        input_batch=tb.input, target_batch=tb.target, epoch=0, batch=tb
    )
    assert torch.isfinite(out["g_total_loss"])


def test_validation_forward_in_unit_range_uses_both_fields() -> None:
    m = _net().eval()
    with torch.no_grad():
        m.head.weight.normal_(0.0, 2.0)
        m.head.bias.normal_(0.0, 2.0)
    strat = object.__new__(FisherRaoGeodesicStrategy)
    strat.loop_state = LoopState()
    strat.env = types.SimpleNamespace(generator=m)
    pred = strat._validation_forward(
        torch.rand(2, 1, 16, 16),
        {
            "field_strength": torch.tensor([0.1, 1.5]),
            "field_strength_target": torch.tensor([7.0, 3.0]),
        },
    ).detach()
    assert float(pred.min()) >= 0.0 and float(pred.max()) <= 1.0


def test_validation_forward_raises_without_both_fields() -> None:
    import pytest

    strat = object.__new__(FisherRaoGeodesicStrategy)
    strat.loop_state = LoopState()
    strat.env = types.SimpleNamespace(generator=_net())
    with pytest.raises(ValueError, match="field_strength"):
        strat._validation_forward(
            torch.rand(1, 1, 16, 16),
            {"field_strength": torch.tensor([0.1])},  # missing target
        )


def test_strategy_registered_and_config_mounted() -> None:
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    assert "fisher_rao_geodesic" in TrainingStrategyFactory.STRATEGY_CLASS_PATHS
    assert "fisher_rao_geodesic" in TrainingStrategyConfigSchema.model_fields


# --- Multi-contrast: contrast_id threaded to the geodesic net ---


def test_contrast_id_threaded_to_model() -> None:
    seen: dict = {}

    def spy(x, *, field_strength, field_strength_target, contrast_id=None, **_):
        seen["cid"] = contrast_id
        return torch.zeros_like(x)

    cid = torch.tensor([0, 1])
    batch = {
        "input": torch.rand(2, 1, 8, 8),
        "target": torch.rand(2, 1, 8, 8),
        "field_strength": torch.tensor([0.1, 0.1]),
        "field_strength_target": torch.tensor([7.0, 7.0]),
        "contrast_id": cid,
    }
    _losses(spy, batch)
    assert seen["cid"] is cid


def test_effective_l1_weight_is_lambda_l1_not_image_losses() -> None:
    """``g_total_loss`` scales exactly with the ``l1`` table weight; ``loss_l1`` does not."""
    net = _net()
    batch = _batch()
    one = _losses(net, batch, l1_weight=1.0)
    ten = _losses(net, batch, l1_weight=10.0)
    # loss_l1 is the raw reconstruction error, independent of the weight.
    assert torch.allclose(one["loss_l1"], ten["loss_l1"])
    # loss_total == lambda_l1 * loss_l1 exactly (no image_losses contribution).
    assert torch.allclose(one["g_total_loss"], one["loss_l1"])
    assert torch.allclose(ten["g_total_loss"], 10.0 * ten["loss_l1"])
