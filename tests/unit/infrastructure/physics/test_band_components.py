"""``band_partition`` (the decomposition) sums back to its input and checks the grid."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.band_components import band_partition
from spectramr.infrastructure.physics.band_partition import (
    acquisition_rho,
    band_edges,
    band_masks,
)


def _masks(n: int = 32) -> torch.Tensor:
    return band_masks(acquisition_rho((n, n), sr_scale=2), band_edges(2, 2, 2.0))


def test_a_full_mask_returns_the_image_and_bands_stack_on_dim_two():
    x = torch.randn(2, 1, 32, 32)
    full = torch.ones(1, 32, 32)
    assert torch.allclose(band_partition(x, full).squeeze(2), x, atol=1e-5)
    assert band_partition(x, _masks()).shape == (2, 1, 4, 32, 32)


def test_mismatched_grid_raises():
    with pytest.raises(ValueError, match="do not match the spatial extent"):
        band_partition(torch.randn(1, 1, 16, 16), _masks())
