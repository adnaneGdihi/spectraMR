"""Volume methods: their layout, their geometry and the constant their map lacks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from spectramr_io.solvers import solver_meta

from spectramr.models.generators.classical_recon_outputs import refuse_undeliverable
from spectramr.models.generators.classical_recon_volumes import (
    geometry_parameters,
    mask_bounds_score,
    phase_scale,
    scored_map_record,
    solve_volume,
    volume_options,
    with_field_geometry,
    without_region_mean,
)


def _model(seen: dict) -> SimpleNamespace:
    def reconstruct(volume, *, mask, **weights):
        seen.update(volume=volume, mask=mask, **weights)
        return SimpleNamespace(outputs={"chi": 2 * volume.real})

    return SimpleNamespace(
        method="qsm_x", phase_scale=None, array_names=(), reconstruct=reconstruct
    )


def test_the_loaders_volumes_reach_the_solver_depth_first() -> None:
    x = torch.arange(48.0).reshape(2, 1, 2, 4, 3)
    mask, seen = (x > 5).float(), {}
    out = solve_volume(_model(seen), x, mask)
    assert seen["volume"].shape == (2, 3, 2, 4) and seen["volume"].is_complex()
    assert torch.equal(seen["volume"][:, 1].real, x[:, 0, ..., 1])
    assert torch.equal(seen["mask"][:, 2], mask[:, 0, ..., 2])
    assert torch.equal(out["chi"], 2 * x[:, 0]) and torch.equal(out["valid"], mask[:, 0])


@pytest.mark.parametrize(
    ("x", "mask"),
    [
        (torch.ones(1, 1, 2, 4, 3), None),
        (torch.ones(1, 2, 2, 4, 3), torch.ones(1, 1, 2, 4, 3)),
        (torch.ones(3, 1, 2, 4), torch.ones(3, 1, 2, 4)),
    ],
)
def test_planted_an_input_that_is_not_a_masked_volume(x, mask) -> None:
    with pytest.raises(ValueError, match="qsm_x"):
        solve_volume(_model({}), x, mask)


def test_geometry_goes_from_row_column_slice_to_the_solvers_axes() -> None:
    got = geometry_parameters((1, 2, 3), (0, 0, 1))
    assert (got["voxel_y"], got["voxel_x"], got["voxel_z"]) == (1, 2, 3)
    assert (got["b0_y"], got["b0_x"], got["b0_z"]) == (0, 0, 1)


def test_planted_a_geometry_stated_in_solver_params_is_refused() -> None:
    meta = {"name": "qsm_x", "outputs": [("chi", "float32", "as_input")], "parameters": {"b0_z": 1}}
    with pytest.raises(ValueError, match=r"data\.quantitative"):
        with_field_geometry(meta, {"b0_z": 0.0}, {"b0_z": 1.0})
    assert with_field_geometry(meta, {}, {"b0_z": 1.0, "voxel_x": 2.0}) == {"b0_z": 1.0}
    with pytest.raises(ValueError, match="not assumed"):
        with_field_geometry(meta, {}, None)


def test_the_mean_leaves_per_item_and_an_empty_region_keeps_its_values() -> None:
    x = torch.tensor([[1.0, 3.0, 99.0], [10.0, 99.0, 30.0]])
    region = torch.tensor([[True, True, False], [True, False, True]])
    out = without_region_mean(x, region)
    assert out[region].tolist() == [-1.0, 1.0, -10.0, 10.0] and out[~region].tolist() == [
        97.0,
        79.0,
    ]
    assert torch.equal(without_region_mean(x, torch.zeros_like(region)), x)
    assert torch.equal(out[region], without_region_mean(x + 7, region)[region])


def test_provenance_names_the_removed_mean_for_susceptibility_only() -> None:
    row = ("float32", "ppm")
    assert "mean" in scored_map_record({"outputs": [("chi", *row)]})["scored_maps"]
    assert scored_map_record({"outputs": [("t1", *row)]}) == {}


def test_a_method_in_radians_gets_phase_and_returns_ppm() -> None:
    x, seen = torch.arange(24.0).reshape(1, 1, 2, 4, 3), {}
    model = _model(seen)
    model.phase_scale = 4.0
    out = solve_volume(model, x, torch.ones_like(x))
    assert torch.equal(seen["volume"].real, 4 * x[:, 0].movedim(-1, 1))
    assert torch.equal(out["chi"], 2 * x[:, 0])


@pytest.mark.parametrize(("unit", "value"), [("rad", None), ("as_input", 4.0), ("rad", 0.0)])
def test_planted_a_phase_scale_the_method_cannot_use(unit, value) -> None:
    with pytest.raises(ValueError, match="phase_rad_per_ppm"):
        phase_scale({"name": "medi", "outputs": [("chi", "float32", unit)]}, value)


def test_a_declared_magnitude_reaches_the_solver_squared_and_is_required() -> None:
    x, seen = torch.ones(1, 1, 2, 4, 3), {}
    model = _model(seen)
    model.array_names = ("magnitude",)
    magnitude = torch.arange(24.0).reshape(x.shape)
    solve_volume(model, x, x, {"magnitude": magnitude})
    assert torch.equal(seen["weights"], magnitude[:, 0].movedim(-1, 1) ** 2)
    with pytest.raises(ValueError, match="magnitude"):
        solve_volume(model, x, x)


def test_planted_magnitude_weights_on_a_method_without_weights() -> None:
    row = {"name": "qsm_x", "coupled": ["slice"], "optional": [], "outputs": [("chi", "f", "u")]}
    with pytest.raises(ValueError, match="magnitude_weights"):
        volume_options(row, None, True)
    assert volume_options({**row, "optional": ["weights"]}, None, True) == (None, ("magnitude",))


@pytest.mark.parametrize(
    ("method", "params", "match"),
    [
        ("pc_background", {}, "object mask"),
        ("constrained_sense", {"values": "phase"}, "'phase'"),
        ("constrained_sense", {"support": 1}, "'support'"),
    ],
)
def test_planted_a_method_or_parameter_that_needs_what_nothing_hands(method, params, match) -> None:
    solvers = pytest.importorskip("spectramr_io.solvers")
    if method not in solvers.list_solvers():
        pytest.skip(f"the installed spectramr_io has no {method}")
    with pytest.raises(ValueError, match=match):
        refuse_undeliverable(solvers.solver_meta(method), params)


def test_a_method_in_the_fields_own_unit_needs_no_phase_scale() -> None:
    assert (
        phase_scale({"name": "qsm_l2", "outputs": [("chi", "float32", "as_input")]}, None) is None
    )


def test_only_a_mask_the_answer_ends_at_bounds_the_score() -> None:
    bounded = {n: mask_bounds_score(solver_meta(n)) for n in ("pdf", "pc_background", "cg_sense")}
    assert bounded == {"pdf": True, "pc_background": False, "cg_sense": False}


def test_a_phase_that_a_voxelwise_fit_reports_needs_no_scale() -> None:
    meta = {"name": "x", "family": "pixelwise_fit", "outputs": [("phase0", "float32", "rad")]}
    assert phase_scale(meta, None) is None
    with pytest.raises(ValueError, match="does not read phase_rad_per_ppm"):
        phase_scale(meta, 4.0)
