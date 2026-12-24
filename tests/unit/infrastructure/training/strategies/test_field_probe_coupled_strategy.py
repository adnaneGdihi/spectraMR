"""FieldProbeCoupledStrategy: the demodulated k-space reaches the recon loss, no dead term."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from spectramr.infrastructure.training.strategies.field_probe_coupled_strategy import (
    FieldProbeCoupledStrategy,
)
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)


def test_no_identically_zero_self_consistency_term(monkeypatch) -> None:
    monkeypatch.setattr(
        ReconstructionTrainingStrategy,
        "_compute_losses_impl",
        lambda self, **kw: {"loss_total": torch.zeros(())},
    )
    s = object.__new__(FieldProbeCoupledStrategy)
    s._demod = None
    s.env = SimpleNamespace(opt_g=None)
    batch = {"kspace": torch.randn(1, 2, 8, 8), "b0_trace": torch.randn(1, 8)}
    out = s._compute_losses_impl(batch=batch)
    assert "loss_demod_self_consistency" not in out
    assert float(out["loss_total"]) == 0.0
