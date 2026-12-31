"""The lesion growth prior: compartments of BraTS codes, the grown densities, bounds and the prior."""

from typing import Any, cast

import pytest
import torch

pytest.importorskip("spectramr_io.growth_step", reason="needs a spectramr_io with the twins")

from spectramr.models.generators.lesion_growth_prior import (
    GRID,
    RHO,
    LesionGrowthPrior,
    compartments,
)


def _mask(cy=60, cx=170):
    """Oedema of radius 20, rim 12, core 6 pixels, as BraTS codes over 255."""
    y, x = torch.meshgrid(*(torch.arange(240),) * 2, indexing="ij")
    r = ((y - cy) ** 2 + (x - cx) ** 2).sqrt()
    codes = torch.zeros(240, 240)
    for radius, code in ((20, 127), (12, 255), (6, 63)):
        codes[r <= radius] = code
    return (codes / 255)[None, None]


def test_compartments_are_nested_and_centred_wherever_the_lesion_is():
    near, far = compartments(_mask()), compartments(_mask(200, 40))
    assert near.shape == (1, 3, GRID, GRID) and torch.equal(near, far)
    whole, inner, core = near[0]
    assert (core <= inner).all() and (inner <= whole).all() and core.sum() > 0
    assert whole.sum() == pytest.approx(3.14159 * 100, rel=0.05)  # radius 10 cells of 2 mm
    assert torch.nonzero(whole).float().mean(0).tolist() == pytest.approx([GRID / 2] * 2, abs=0.6)


def test_growth_reaches_the_target_area_and_later_for_a_larger_one():
    anatomy = torch.ones(2, 1, GRID, GRID)
    ones = torch.ones(2, GRID, GRID)
    target = torch.tensor([60.0, 250.0])
    density, day = LesionGrowthPrior.grow(anatomy, ones, ones * RHO, ones * 0, target)
    area = (density > 0.16).sum((-2, -1)).float()
    assert torch.allclose(area, target, rtol=0.2)
    assert day[1] > day[0] > 0 and density.min() >= 0 and density.max() <= 1


def test_the_untrained_model_is_fisher_kpp_and_its_fields_stay_bounded():
    torch.manual_seed(0)
    model = LesionGrowthPrior()
    anatomy = torch.ones(2, 1, GRID, GRID)
    d_scale, r0, r1 = model.fields(torch.randn(2, model.latent), anatomy)
    assert torch.allclose(d_scale, torch.ones_like(d_scale))
    assert torch.allclose(r0, torch.full_like(r0, RHO)) and not r1.any()
    assert model.levels().tolist() == pytest.approx([0.16, 0.8, 0.95], abs=0.01)
    torch.nn.init.constant_(cast(torch.Tensor, cast(Any, model.decoder[-1]).bias), 50.0)
    d_scale, r0, r1 = model.fields(torch.zeros(2, model.latent), anatomy)
    assert d_scale.max() < 2.02 and r0.max() < 0.033 and r1.max() < 0.0241


def test_forward_has_gradients_and_refuses_another_grid():
    torch.manual_seed(0)
    model = LesionGrowthPrior()
    x = torch.cat([compartments(_mask()), torch.ones(1, 1, GRID, GRID)], 1)
    out, mu, logvar = model(x, torch.randn(1, model.latent), posterior=True)
    assert out.shape == (1, 3, GRID, GRID) and mu.shape == logvar.shape == (1, 16)
    out.mean().backward()
    assert cast(Any, model.decoder[-1]).weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="needs"):
        model(torch.zeros(1, 4, 32, 32))


def test_the_fitted_prior_draws_round_the_posterior():
    model = LesionGrowthPrior()
    gen = torch.Generator().manual_seed(0)
    mu = torch.randn(4000, model.latent, generator=gen) * 0.5 + 2.0
    model.fit_prior(mu, torch.full_like(mu, -20.0))
    drawn = model.draw(torch.randn(4000, model.latent, generator=gen))
    assert float(drawn.mean()) == pytest.approx(2.0, abs=0.05)
    assert float(drawn.std()) == pytest.approx(0.5, abs=0.03)
