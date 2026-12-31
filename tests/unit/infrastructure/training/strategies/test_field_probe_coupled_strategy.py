"""FieldProbeCoupledStrategy: the demodulated k-space reaches the recon loss, no dead term."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.training.strategies.field_probe_coupled_strategy import (
    FieldProbeCoupledStrategy,
)
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from tests.unit.infrastructure.training.strategies._shared_step_stub import shared_step_stub


def test_no_identically_zero_self_consistency_term(monkeypatch) -> None:
    monkeypatch.setattr(
        ReconstructionTrainingStrategy,
        "_compute_losses_impl",
        shared_step_stub(lambda self, **kw: {"loss_total": torch.zeros(())}),
    )
    s = object.__new__(FieldProbeCoupledStrategy)
    s._demod = None
    s.env = SimpleNamespace(opt_g=None)
    s.config = SimpleNamespace(model=SimpleNamespace(model_domain="image"))  # ty: ignore[invalid-assignment]
    batch = {"kspace": torch.randn(1, 2, 8, 8), "b0_trace": torch.randn(1, 8)}
    out = s._compute_losses_impl(input_batch=torch.zeros(1, 2, 8, 8), batch=batch)
    assert "loss_demod_self_consistency" not in out
    assert float(out["loss_total"]) == 0.0


def test_the_model_reads_the_demodulated_kspace(monkeypatch) -> None:
    """Only the batch's k-space was patched, so the generator still saw the drifted image."""
    seen: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(
        ReconstructionTrainingStrategy,
        "_compute_losses_impl",
        shared_step_stub(lambda self, **kw: seen.update(kw) or {"loss_total": kw["input_batch"].square().sum()}),
    )
    s = object.__new__(FieldProbeCoupledStrategy)
    s._demod = None
    s.env = SimpleNamespace(opt_g=None)  # ty: ignore[invalid-assignment]
    s.config = SimpleNamespace(model=SimpleNamespace(model_domain="image"))  # ty: ignore[invalid-assignment]
    # Per-line phases move the magnitude of the image, so the demodulator gets a gradient.
    s.adapter_chains = {"pre_model": [lambda x: x.abs().square().sum(1, keepdim=True).sqrt()]}
    kspace = torch.randn(1, 4, 8, 8, dtype=torch.complex64)
    batch = {"kspace": kspace, "b0_trace": 1e-9 * torch.randn(1, 8)}
    prepared = torch.zeros(1, 1, 8, 8)
    s._compute_losses_impl(input_batch=prepared, batch=batch)
    corrected = seen["batch"]["kspace"]  # ty: ignore[invalid-argument-type]
    expected = ifft2c(corrected).abs().square().sum(1, keepdim=True).sqrt()
    assert torch.allclose(seen["input_batch"], expected, atol=1e-6)
    assert not torch.allclose(corrected, kspace)
    seen["input_batch"].pow(4).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in s._demod.parameters())  # ty: ignore[missing-attribute]

    with pytest.raises(ValueError, match="demodulated"):
        s._compute_losses_impl(input_batch=torch.zeros(1, 2, 8, 8), batch=batch)
