"""project_residual: exact on the bins it moves, bit-identical on the bins it leaves."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.infrastructure.physics.residual_disc import project_residual
from spectramr.infrastructure.physics.whitened_guard_dc import committed_unit_cholesky

SIGMA = 0.0217
RADIUS = 3.0 * SIGMA


def _factors() -> tuple[torch.Tensor, torch.Tensor]:
    unit = committed_unit_cholesky()
    return unit.to(torch.complex64), torch.linalg.inv(unit).to(torch.complex64)


def _mix(matrix: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ij,bjhw->bihw", matrix, k)


@pytest.mark.parametrize("scale", [1e0, 1e2, 1e6, 1e8, 1e12])
def test_a_binding_bin_lands_on_the_disc_at_any_prediction_magnitude(scale: float) -> None:
    """A diverged prediction is pulled to within c*sigma of y, not left at ~1e-7 |k_pred|."""
    unwhiten, whiten = _factors()
    g = torch.Generator().manual_seed(0)
    y = 30.0 * torch.randn(2, 4, 8, 8, dtype=torch.complex64, generator=g)
    k_pred = scale * torch.randn(2, 4, 8, 8, dtype=torch.complex64, generator=g)
    out, bind = project_residual(k_pred, y, torch.tensor(RADIUS), unwhiten, whiten=whiten)
    assert bool(bind.all())
    w = _mix(whiten, out - y)
    assert float(w.abs().max()) <= RADIUS * (1 + 1e-4)
    basis_bound = torch.linalg.matrix_norm(unwhiten, ord=2).item() * math.sqrt(4) * RADIUS
    assert float((out - y).abs().max()) <= basis_bound * (1 + 1e-4)


def test_bins_no_channel_binds_on_come_back_bit_identical_beside_diverged_ones() -> None:
    unwhiten, whiten = _factors()
    g = torch.Generator().manual_seed(1)
    y = 30.0 * torch.randn(1, 4, 8, 8, dtype=torch.complex64, generator=g)
    phase = torch.exp(1j * 2 * math.pi * torch.rand(1, 4, 8, 8, generator=g)).to(torch.complex64)
    k_pred = y + 0.5 * RADIUS / 3.0 * _mix(unwhiten, phase)
    diverged = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    diverged[..., ::2, :] = True
    k_pred = torch.where(diverged, 1e12 * phase, k_pred)
    out, bind = project_residual(k_pred, y, torch.tensor(RADIUS), unwhiten, whiten=whiten)
    calm = ~diverged.expand_as(k_pred)
    assert not bool(bind[calm].any())
    assert torch.equal(out[calm], k_pred[calm])
    assert float((out - y)[~calm].abs().max()) < 1.0
