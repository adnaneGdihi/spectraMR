"""MedGS reads k-space coordinates; an image has no route into the representation."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.gaussian_splatting.medgs import MedGS


def test_an_image_is_refused_instead_of_being_replaced_by_a_grid() -> None:
    model = MedGS(num_gaussians=4, volume_shape=(8, 8, 8))
    with pytest.raises(ValueError, match="takes no image"):
        model(torch.randn(1, 8, 16, 16))


def test_coordinates_give_one_differentiable_sample_each() -> None:
    model = MedGS(num_gaussians=4, volume_shape=(8, 8, 8))
    out = model(torch.rand(5, 3))
    assert out.shape == (5,) and out.is_complex()
    out.abs().sum().backward()
    assert model._coeffs.grad.abs().sum() > 0  # ty: ignore[missing-union-attribute]
