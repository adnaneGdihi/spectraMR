"""LOUPE's hard top-k evaluation mask selects through spectramr_io."""

from __future__ import annotations

import types

import torch

from spectramr.infrastructure.training.strategies.loupe_strategy import LOUPEStrategy
from tests.unit.infrastructure.training.strategies._shared_step_stub import shared_step_stub
from tests.utils.select_spy import observe_select


def test_hard_topk_eval_mask_uses_spectramr_io_ties_by_lower_index() -> None:
    s = object.__new__(LOUPEStrategy)
    s._adaptive_cfg = types.SimpleNamespace(budget="hard_topk", target_rate=0.375)
    logits = torch.tensor([[0.0, 2.0, 1.0, 2.0, 2.0, 0.0, 2.0, 1.0]], requires_grad=True)
    with observe_select() as calls:
        keep = s._eval_mask(logits)
    assert calls == ["select:topk"]
    assert keep.tolist() == [[0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]
    picked = logits.detach()[keep.bool()]
    assert torch.equal(picked, torch.topk(logits.detach(), 3, dim=-1).values.flatten())


def test_the_density_penalty_is_the_squared_gap_to_the_target_rate(monkeypatch) -> None:
    from types import SimpleNamespace
    from typing import Any

    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    s: Any = object.__new__(LOUPEStrategy)
    s.device = torch.device("cpu")
    s.env = SimpleNamespace(generator=SimpleNamespace(training=True))
    s._adaptive_cfg = SimpleNamespace(
        enabled=True,
        target_rate=0.3,
        density_penalty_lambda=2.0,
        annealing=SimpleNamespace(tau_init=1.0, tau_final=0.1, anneal_steps=10),
    )
    s._mask_logits = torch.nn.Parameter(torch.linspace(-2.0, 1.0, 16))
    s._steps_seen, s._owned_modules, s._owned_wrappers = 0, {}, {}
    s.call_owned = lambda name: s._mask_logits
    monkeypatch.setattr(
        ReconstructionTrainingStrategy, "_compute_losses_impl", shared_step_stub(lambda self, **kw: {})
    )
    x = torch.rand(1, 2, 16, 16)
    got = s._compute_losses_impl(input_batch=x, target_batch=x)["loss_density_penalty"]
    gap = torch.sigmoid(s._mask_logits).mean() - torch.tensor(0.3)
    assert torch.equal(got, 2.0 * gap.pow(2))
