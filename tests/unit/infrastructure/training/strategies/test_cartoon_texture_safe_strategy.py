"""Tests for CartoonTextureSafeStrategy (B-2.5)."""

from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.cartoon_texture_safe_strategy import (
    CartoonTextureSafeStrategy,
)
from spectramr.models.losses.cartoon_texture_loss import CartoonTextureSafeLoss
from tests.unit.infrastructure.training.strategies._inline_step import (
    inline_step,
    inline_strategy,
)


class _TinyRestorer(nn.Module):
    """A minimal image->image restorer stand-in (B-2.5 is generator-agnostic)."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        return self.body(x)


def _batch() -> dict:
    return {"input": torch.rand(2, 1, 32, 32), "target": torch.rand(2, 1, 32, 32)}


def _losses(model, batch: dict, ct: CartoonTextureSafeLoss, lambda_ct: float = 0.5) -> dict:
    strategy = inline_strategy(
        CartoonTextureSafeStrategy, model, {"l1": 1.0}, _ct_loss=ct, _ct_lambda_ct=lambda_ct
    )
    return inline_step(strategy, batch)


def test_loss_keys_and_finite() -> None:
    out = _losses(_TinyRestorer(), _batch(), CartoonTextureSafeLoss(n_iter=5))
    assert {"g_total_loss", "loss_l1", "loss_cartoon", "loss_texture"} <= set(out)
    assert torch.isfinite(out["g_total_loss"])


@pytest.mark.parametrize("lambda_ct", [0.0, 0.5])
def test_loss_reduces(lambda_ct: float) -> None:
    torch.manual_seed(0)
    m = _TinyRestorer()
    ct = CartoonTextureSafeLoss(n_iter=5)
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    batch = _batch()
    first = None
    out = None
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        out = _losses(m, batch, ct, lambda_ct=lambda_ct)
        out["g_total_loss"].backward()
        opt.step()
        if first is None:
            first = float(out["g_total_loss"].detach())
    assert out is not None and first is not None
    assert float(out["g_total_loss"].detach()) < first


@pytest.mark.parametrize("lambda_ct", [0.0, 0.5])
def test_the_prior_gets_a_backward_only_when_it_is_weighted(lambda_ct: float) -> None:
    ct = CartoonTextureSafeLoss(n_iter=2)
    seen: list[bool] = []
    compute = ct.compute
    ct.compute = lambda pred, target: seen.append(pred.requires_grad) or compute(pred, target)
    out = _losses(_TinyRestorer(), _batch(), ct, lambda_ct=lambda_ct)
    assert seen == [lambda_ct > 0]  # once, for both logged parts
    assert out["loss_cartoon"].item() > 0 and out["g_total_loss"].requires_grad


def test_compute_losses_accepts_canonical_trainingbatch() -> None:
    from spectramr.data.batch_types import BatchAdapter

    tb = BatchAdapter.from_dict(_batch())
    strat = inline_strategy(
        CartoonTextureSafeStrategy,
        _TinyRestorer(),
        {"l1": 1.0},
        _ct_loss=CartoonTextureSafeLoss(n_iter=5),
        _ct_lambda_ct=0.5,
    )
    out = strat._compute_losses_impl(input_batch=tb.input, target_batch=tb.target, epoch=0, batch=tb)
    assert torch.isfinite(out["g_total_loss"])


def test_validation_forward_in_unit_range() -> None:
    m = _TinyRestorer().eval()
    strat = object.__new__(CartoonTextureSafeStrategy)
    strat.loop_state = LoopState()
    strat.env = types.SimpleNamespace(generator=m)
    strat._ct_loss = CartoonTextureSafeLoss(n_iter=5)
    pred = strat._validation_forward(torch.rand(2, 1, 32, 32), {}).detach()
    assert float(pred.min()) >= 0.0 and float(pred.max()) <= 1.0


def test_score_cartoon_emits_fidelity() -> None:
    torch.manual_seed(0)
    m = _TinyRestorer().eval()
    strat = object.__new__(CartoonTextureSafeStrategy)
    strat.loop_state = LoopState()
    strat.env = types.SimpleNamespace(generator=m)
    strat._ct_loss = CartoonTextureSafeLoss(n_iter=5)
    out = strat._score_cartoon(torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32), {})
    assert "val_cartoon_fidelity" in out
    assert 0.0 <= out["val_cartoon_fidelity"] <= 1.0


def test_strategy_registered_and_config_mounted() -> None:
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    assert "cartoon_texture_safe" in TrainingStrategyFactory.STRATEGY_CLASS_PATHS
    assert "cartoon_texture_safe" in TrainingStrategyConfigSchema.model_fields
