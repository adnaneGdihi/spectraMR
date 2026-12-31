"""An averaged KAN layer keeps drawing its own function when the live layer moves its knots."""

from __future__ import annotations

import copy

import torch

from spectramr.infrastructure.optimization.ema import ModelEma
from spectramr.models.blocks.kan_layer import KANLayer
from spectramr.models.blocks.kan_regrid import regrid, state_on_grids_of


def _smooth_layer() -> KANLayer:
    """Coefficients on a slow curve, so the spline is one another grid can also draw."""
    torch.manual_seed(0)
    layer = KANLayer(3, 2, grid_size=8)
    ramp = torch.linspace(0.0, 2.0, layer.spline_weight.shape[-1])
    layer.spline_weight.data = torch.sin(ramp + torch.rand(2, 3, 1))
    return layer


def _inputs() -> torch.Tensor:
    torch.manual_seed(1)
    return 0.6 * torch.randn(4000, 3).clamp(-1.5, 1.5)


def test_regrid_keeps_the_function() -> None:
    layer, live, x = _smooth_layer(), _smooth_layer(), _inputs()
    live.update_grid_from_samples(x)
    before = layer(x)
    regrid(layer, live.grid)
    assert torch.equal(layer.grid, live.grid)
    assert (layer(x) - before).abs().max() < 1e-2 * before.std()


def test_coinciding_knots_leave_finite_coefficients() -> None:
    layer = _smooth_layer()
    grid = layer.grid.clone()
    grid[:, 5:8] = grid[:, 5:6]
    regrid(layer, grid)
    assert torch.isfinite(layer.spline_weight).all()


def test_the_average_follows_a_refit() -> None:
    model, x = torch.nn.Sequential(_smooth_layer()), _inputs()
    ema = ModelEma(model, decay=0.999, warmup=False)
    before = model(x)
    model[0].update_grid_from_samples(x)
    assert model[0]._grid_version == 1
    # The live function did not move, so neither may its average.
    for _ in range(3):
        ema.update(model)
    assert torch.allclose(ema.module[0].grid, model[0].grid)
    assert (ema.module(x) - before).abs().max() < 1e-2 * before.std()


def test_a_state_moves_to_the_reference_grids_and_the_inputs_stay() -> None:
    model, x = torch.nn.Sequential(_smooth_layer(), _smooth_layer().requires_grad_(False)), _inputs()
    other = copy.deepcopy(model)
    other[0].update_grid_from_samples(x)
    state, reference = model.state_dict(), other.state_dict()
    kept = {k: v.clone() for k, v in state.items()}
    moved = state_on_grids_of(other, state, reference)
    assert torch.equal(moved["0.grid"], reference["0.grid"])
    assert moved["1.spline_weight"] is state["1.spline_weight"]  # already on its grid
    assert all(torch.equal(state[k], kept[k]) for k in kept)
    layer = _smooth_layer()
    layer.load_state_dict({k[2:]: v for k, v in moved.items() if k.startswith("0.")})
    assert (layer(x) - model[0](x)).abs().max() < 1e-2 * model[0](x).std()


def test_a_wider_grid_keeps_the_function_where_the_old_one_defined_it() -> None:
    torch.manual_seed(1)
    layer, wide, x = _smooth_layer(), _smooth_layer(), 0.9 * torch.rand(4000, 3)
    layer.update_grid_from_samples(x)  # knots on [0, 0.9] only
    before = layer(x)
    regrid(layer, wide.grid)
    assert (layer(x) - before).abs().max() < 1e-2 * before.std()
