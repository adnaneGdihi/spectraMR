"""Regression test for the 2026-06 audit fix to ``SpatiotemporalMRFReconStrategy``.

The SFC-Beltrami regulariser (``mu_reg``/``nu_reg``) derived ``mu``/``nu`` from
the no-grad ``input_batch``, so it was a constant w.r.t. model parameters
(zero gradient) and ``lambda_mu``/``lambda_nu`` were inert. It now derives from
the model output ``recon`` so the regulariser has a gradient path.
"""
from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn as nn

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.mrf_kspace_strategies import (
    SpatiotemporalMRFReconStrategy,
)
from tests.utils.weight_table_stub import weight_table


class _Gen(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(4, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B,C,T,H,W] -> [B,P,H,W]
        return self.conv(x.mean(dim=2))


def _stmrf_with(monkeypatch, **lambdas):
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    monkeypatch.setattr(BaseTrainingStrategy, "__init__", lambda self, env=None, **kw: None)
    s = object.__new__(SpatiotemporalMRFReconStrategy)
    s.loop_state = LoopState()
    s.config = types.SimpleNamespace(
        losses=types.SimpleNamespace(
            image_losses=[{"name": "l1", "weight": 1.0}], kspace_losses=[], complex_losses=[]
        ),
        training=types.SimpleNamespace(
            spatiotemporal_mrf_recon=types.SimpleNamespace(**lambdas)
        ),
    )
    SpatiotemporalMRFReconStrategy.__init__(s, env=None)
    return s


def test_declared_beltrami_lambda_raises_without_a_solver(monkeypatch) -> None:
    import pytest

    for lam in ({"lambda_mu": 0.01, "lambda_nu": 0.0}, {"lambda_mu": 0.0, "lambda_nu": 0.01}):
        with pytest.raises(ValueError, match="Beltrami"):
            _stmrf_with(monkeypatch, **lam)


def test_zero_lambdas_train_plain_l1_with_no_surrogate_terms(monkeypatch) -> None:
    s = _stmrf_with(monkeypatch, lambda_mu=0.0, lambda_nu=0.0)
    gen = _Gen()
    s._loss_weight_table = weight_table({"l1": 1.0})
    s.env = types.SimpleNamespace(generator=gen)
    inp = torch.randn(1, 4, 2, 8, 8)
    target = torch.zeros(1, 3, 8, 8)
    out = s._compute_losses_impl(inp, target, epoch=0)
    assert "stmrf_mu_reg" not in out
    assert torch.allclose(out["g_total_loss"], out["stmrf_param_fidelity"])


def test_riemannian_mrf_diffusion_raises_naming_the_fingerprint() -> None:
    import pytest

    from spectramr.infrastructure.training.strategies.mrf_kspace_strategies import (
        RiemannianMRFDiffusionStrategy,
    )

    s = object.__new__(RiemannianMRFDiffusionStrategy)
    s.loop_state = LoopState()
    s._loss_weight_table = weight_table({"l2": 1.0})
    s.env = types.SimpleNamespace(generator=None)
    s.sigma_min, s.sigma_max = 0.01, 1.0
    theta = torch.rand(2, 5) * 0.2 + 0.4
    with pytest.raises(ValueError, match="fingerprint"):
        s._compute_losses_impl(theta, theta, 0, batch={"input": theta})


def test_riemannian_sigma_bounds_are_made_on_the_device(monkeypatch) -> None:
    """``torch.tensor(..., device=cuda)`` blocks on a host copy; the bounds are drawn each step."""
    from spectramr.infrastructure.physics.manifolds.bloch_mrf_manifold import BlochMRFManifold
    from spectramr.infrastructure.training.strategies.mrf_kspace_strategies import (
        RiemannianMRFDiffusionStrategy,
    )

    class _Score(nn.Module):
        def forward(self, theta, *args, **kwargs):
            return torch.zeros_like(theta)

    strategy: Any = object.__new__(RiemannianMRFDiffusionStrategy)
    strategy.env = types.SimpleNamespace(generator=_Score())
    strategy._loss_weight_table = weight_table({"l2": 1.0})
    strategy.loop_state = LoopState()
    strategy.sigma_min, strategy.sigma_max = 0.01, 0.5
    strategy.manifold = BlochMRFManifold()
    theta, fingerprint = torch.tensor([[1.0, 0.1, 1.0, 0.0, 1.0]]), torch.randn(1, 8)
    monkeypatch.setattr(torch, "tensor", None)
    out = strategy._compute_losses_impl(theta, theta, epoch=0, fingerprint=fingerprint)
    assert torch.isfinite(out["g_total_loss"])


def test_riemannian_dsm_weighs_every_noise_level_alike() -> None:
    """A zero score costs ``E|noise|^2 = 1`` at every sigma, not ``1 / sigma^2``."""
    from spectramr.infrastructure.physics.manifolds.bloch_mrf_manifold import BlochMRFManifold
    from spectramr.infrastructure.training.strategies.mrf_kspace_strategies import (
        RiemannianMRFDiffusionStrategy,
    )

    strategy: Any = object.__new__(RiemannianMRFDiffusionStrategy)
    strategy.env = types.SimpleNamespace(generator=lambda theta, *_a: torch.zeros_like(theta))
    strategy._loss_weight_table = weight_table({"l2": 1.0})
    strategy.loop_state = LoopState()
    strategy.manifold = BlochMRFManifold()
    theta = torch.tensor([[1.0, 0.1, 1.0, 0.0, 1.0]]).expand(512, 5)
    for sigma in (0.01, 1.0):
        strategy.sigma_min = strategy.sigma_max = sigma
        torch.manual_seed(0)
        out = strategy._compute_losses_impl(theta, theta, epoch=0, fingerprint=torch.ones(512, 8))
        assert abs(float(out["riemannian_mrf_dsm"]) - 1.0) < 0.1
