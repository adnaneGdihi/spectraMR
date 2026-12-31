"""HybridQMapGenerator refuses test-time-optimisation knobs it cannot run (#2307)."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.hybrid_pinn import HybridQMapGenerator


@pytest.mark.parametrize(
    "knob", [{"enable_tto": True}, {"tto_steps": 5}, {"tto_lambda_div_free": 1.0}]
)
def test_tto_knobs_raise_instead_of_being_absorbed(knob: dict) -> None:
    with pytest.raises(ValueError, match="test-time optimisation"):
        HybridQMapGenerator(input_dim=1, feature_dim=8, **knob)


def test_without_tto_knobs_the_model_builds() -> None:
    model = HybridQMapGenerator(in_channels=2, feature_dim=8)
    assert model.input_dim == 2


def test_the_constructor_is_the_one_enforcer_and_names_the_new_block() -> None:
    """The ``OPTION_SCHEMA`` copy of the rule is gone; the raise points at its replacement."""
    assert not hasattr(HybridQMapGenerator, "OPTION_SCHEMA")
    with pytest.raises(ValueError, match=r"validation\.scoring\.test_time_optimization"):
        HybridQMapGenerator(input_dim=1, feature_dim=8, enable_tto=True)


SPIN_ECHO = {"TE": 18.4, "TR": 500.0, "TI": -1.0, "contrast_type": "spin_echo"}


def test_forward_renders_one_image_that_trains_the_maps() -> None:
    """The forward returned a tuple of maps, so an image loss trained T1 alone."""
    torch.manual_seed(0)
    model = HybridQMapGenerator(in_channels=1, feature_dim=8)  # ty: ignore[abstract-class-instantiation]
    image = model(torch.rand(2, 1, 16, 16), acquisition_params=SPIN_ECHO)
    assert image.shape == (2, 1, 16, 16)
    for value in model.last_tissue_params.values():  # ty: ignore[missing-union-attribute]
        value.retain_grad()
    image.square().sum().backward()
    assert all(v.grad.abs().sum() > 0 for v in model.last_tissue_params.values())  # ty: ignore[missing-union-attribute]


def test_off_grid_points_are_rendered() -> None:
    model = HybridQMapGenerator(in_channels=1, feature_dim=8)  # ty: ignore[abstract-class-instantiation]
    coords = torch.rand(2, 50, 2) * 2 - 1
    out = model(torch.rand(2, 1, 16, 16), query_coords=coords, acquisition_params=SPIN_ECHO)
    assert out.shape == (2, 1, 50)


def test_a_render_without_acquisition_parameters_is_refused() -> None:
    model = HybridQMapGenerator(in_channels=1, feature_dim=8)  # ty: ignore[abstract-class-instantiation]
    with pytest.raises(ValueError, match="acquisition_params"):
        model(torch.rand(1, 1, 16, 16))
    with pytest.raises(ValueError, match="out_channels"):
        HybridQMapGenerator(in_channels=1, out_channels=2)  # ty: ignore[abstract-class-instantiation]
