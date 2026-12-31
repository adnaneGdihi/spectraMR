"""The 3-D lesion growth prior: neutral when untrained, one connected body, gradients."""

import pytest
import torch
from scipy import ndimage

pytest.importorskip("spectramr_io.growth_step", reason="needs a spectramr_io with the twins")

from spectramr.models.generators.lesion_growth_prior import RHO
from spectramr.models.generators.lesion_growth_prior_3d import (
    CELL_MM_3D,
    GRID_3D,
    LesionGrowthPrior3d,
)


def test_growth_is_one_body_of_the_target_volume():
    ones = torch.ones(1, GRID_3D, GRID_3D, GRID_3D)
    density, _ = LesionGrowthPrior3d.grow(
        ones[:, None], ones, ones * RHO, ones * 0, torch.tensor([500.0])
    )
    mask = (density[0] > 0.16).numpy()
    assert density.shape == ones.shape and ndimage.label(mask)[1] == 1
    assert mask.sum() == pytest.approx(500, rel=0.3)


def test_the_untrained_model_is_neutral_and_has_gradients():
    torch.manual_seed(0)
    model = LesionGrowthPrior3d()
    d = torch.ones(32, 40, 36)
    d_scale, r0, r1 = model.fields_on(
        d, (CELL_MM_3D, CELL_MM_3D, CELL_MM_3D), (16, 20, 18), torch.zeros(1, model.latent)
    )
    assert d_scale.shape == d.shape and torch.allclose(d_scale, torch.ones_like(d))
    assert torch.allclose(r0, torch.ones_like(d), atol=1e-5) and not r1.any()
    anatomy = torch.ones(1, 1, GRID_3D, GRID_3D, GRID_3D)
    d_scale, r0, r1 = model.fields(torch.zeros(1, model.latent), anatomy)
    (d_scale + r0).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
