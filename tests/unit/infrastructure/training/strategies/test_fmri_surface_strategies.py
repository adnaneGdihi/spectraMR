"""RiemannianDFC / HRF validation denoise: a perfect score recovers the clean target."""

from __future__ import annotations

import types

import torch
import torch.nn as nn

from spectramr.infrastructure.physics.manifolds.spd_manifold import SPDManifold
from spectramr.infrastructure.training.strategies.fmri_surface_strategies import (
    HRFManifoldDiffusionStrategy,
    RiemannianDFCDiffusionStrategy,
)


class _Computer:
    def compute(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"max_err": (pred - target).abs().max()}


class _PerfectScore(nn.Module):
    """The minimiser of each arm's training loss.

    SPD noise is already scaled by sigma, so its target is ``-noise / sigma``. HRF noise is unit
    variance, ``noisy = clean + sigma * noise``, so ``-noise / sigma = (clean - noisy) / sigma**2``.
    """

    def __init__(self, clean: torch.Tensor, spd: bool) -> None:
        super().__init__()
        self.clean, self.spd = clean, spd

    def forward(self, noisy: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        if self.spd:
            return SPDManifold(n=noisy.shape[-1]).log_map(noisy, self.clean) / sigma.view(-1, 1, 1)
        return (self.clean - noisy) / sigma.view(-1, 1).square()


def _strategy(cls: type, gen: nn.Module) -> object:
    s = object.__new__(cls)
    s.env = types.SimpleNamespace(generator=gen)
    s.device = torch.device("cpu")
    s.sigma_min, s.sigma_max = 1e-2, 1.0
    s._validation_computer = _Computer()
    s.config = None
    return s


def test_hrf_validation_with_a_perfect_score_denoises_to_clean() -> None:
    clean = torch.randn(3, 16, dtype=torch.float64)
    s = _strategy(HRFManifoldDiffusionStrategy, _PerfectScore(clean, spd=False))
    assert s.validation_step(clean, clean)["val_max_err"] < 1e-9


def test_dfc_validation_with_a_perfect_score_denoises_to_clean() -> None:
    a = torch.randn(3, 4, 4, dtype=torch.float64)
    clean = a @ a.transpose(-1, -2) + 4 * torch.eye(4, dtype=torch.float64)
    s = _strategy(RiemannianDFCDiffusionStrategy, _PerfectScore(clean, spd=True))
    assert s.validation_step(clean, clean)["val_max_err"] < 1e-6
