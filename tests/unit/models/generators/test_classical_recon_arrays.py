"""The owners of the arrays a ``classical_recon`` method reads."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.models.generators.classical_recon_arrays import (
    ARRAY_OWNERS,
    arrays_to_collect,
    solver_arrays,
    target_map_stack,
)
from spectramr.models.generators.classical_recon_axes import DELIVERED_AXES


def _data(**blocks) -> SimpleNamespace:
    scan = SimpleNamespace(enabled=False, source="yaml_inline", fields=[], defaults={})
    flow = SimpleNamespace(enabled=False, venc=1.0, encoding_scheme="four_point_reference")
    quantitative = SimpleNamespace(input_maps=[])
    owners = {"acquisition_metadata": scan, "phase_contrast": flow, "quantitative": quantitative}
    return SimpleNamespace(**{**owners, **blocks})


@pytest.mark.parametrize("name", ["te", "ti", "flip_angle", "b_values", "venc", "b1", "t1"])
def test_planted_an_undeclared_owner_raises(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        solver_arrays([name], _data(), {}, torch.device("cpu"))


def test_venc_is_one_per_encoded_direction() -> None:
    flow = SimpleNamespace(enabled=True, venc=1.5, encoding_scheme="four_point_reference")
    out = solver_arrays(["venc"], _data(phase_contrast=flow), {}, torch.device("cpu"))
    assert out["venc"].tolist() == [1.5, 1.5, 1.5]


def test_b_values_come_from_the_batch_and_must_be_shared() -> None:
    scan = SimpleNamespace(enabled=True, source="bids_json", fields=["b_value"], defaults={})
    data = _data(acquisition_metadata=scan)
    batch = {"b_values": torch.tensor([[0.0, 800.0], [0.0, 800.0]])}
    out = solver_arrays(["b_values"], data, batch, torch.device("cpu"))
    assert out["b_values"].tolist() == [0.0, 800.0]
    with pytest.raises(ValueError, match="share"):
        solver_arrays(
            ["b_values"],
            data,
            {"b_values": torch.tensor([[0.0, 1.0], [0.0, 2.0]])},
            torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="no 'b_values'"):
        solver_arrays(["b_values"], data, {}, torch.device("cpu"))


@pytest.mark.parametrize("axis", ["echo", "diffusion_encoding", "flip_angle"])
def test_the_series_axes_come_from_the_quantitative_contrasts_route(axis: str) -> None:
    declared = DELIVERED_AXES[axis].declared
    block = SimpleNamespace(enabled=True, input_source="contrasts")
    assert declared(SimpleNamespace(dataset_type="quantitative", quantitative=block))
    block.input_source = "maps"
    assert not declared(SimpleNamespace(dataset_type="quantitative", quantitative=block))


_MAPS = {"outputs": [("t1", "float32", "ms"), ("t2", "float32", "ms"), ("r2", "float32", "1/ms")]}


def test_a_voxel_the_method_calls_invalid_is_nan_in_every_map() -> None:
    valid = torch.ones(1, 2, 2)
    valid[0, 0, 1] = 0
    outputs = {"t1": torch.full((1, 2, 2), 900.0), "t2": torch.full((1, 2, 2), 50.0)}
    data = SimpleNamespace(quantitative=SimpleNamespace(target_maps=["t1", "t2"]))
    maps = target_map_stack({**outputs, "valid": valid}, data, _MAPS)
    assert maps.shape == (1, 2, 2, 2)
    assert torch.equal(torch.isnan(maps), (valid == 0)[:, None].expand_as(maps))
    assert torch.isfinite(target_map_stack(outputs, data, _MAPS)).all()


def test_planted_target_maps_of_two_units_are_refused() -> None:
    outputs = {"t2": torch.ones(1, 2, 2), "r2": torch.ones(1, 2, 2)}
    data = SimpleNamespace(quantitative=SimpleNamespace(target_maps=["t2", "r2"]))
    with pytest.raises(ValueError, match="mixes units"):
        target_map_stack(outputs, data, _MAPS)


def test_an_r2star_target_map_has_a_method_that_delivers_it_in_the_schema_s_unit() -> None:
    from spectramr.config.schemas.data.modality_maps import QuantitativeConfigSchema
    from spectramr.models.generators.classical_recon import solver_meta

    QuantitativeConfigSchema(enabled=True, target_maps=["r2star"], input_source="contrasts")
    assert ("r2star", "float32", "1/ms") in solver_meta("r2star_varpro")["outputs"]


@pytest.mark.parametrize(
    ("name", "key", "field", "row", "gives"),
    [
        ("delay", "post_label_delay_ms", "PLD", [500.0, 1800.0], [0.5, 1.8]),
        ("label", "asl_label", "asl_label", [1.0, -1.0], [1.0, -1.0]),
        ("offsets", "offsets_ppm", "offset_ppm", [-3.5, 3.5], [-3.5, 3.5]),
    ],
)
def test_a_series_value_comes_from_the_records_before_the_config(
    name, key, field, row, gives
) -> None:
    cpu = torch.device("cpu")
    left = SimpleNamespace(enabled=True, source="yaml_inline", fields=[field], defaults={})
    data = _data(acquisition_metadata=left)
    out = solver_arrays([name], data, {key: torch.tensor([row, row])}, cpu)[name]
    torch.testing.assert_close(out, torch.tensor(gives))
    with pytest.raises(ValueError, match="share"):
        solver_arrays([name], data, {key: torch.tensor([row, row[::-1]])}, cpu)
    with pytest.raises(ValueError, match=f"no '{key}'"):
        solver_arrays([name], data, {}, cpu)
    trial = ARRAY_OWNERS[name].trial
    assert trial(data, {}) is None  # ty: ignore[not-callable]
    torch.testing.assert_close(trial(data, {key: torch.tensor(row)}), torch.tensor(gives))  # ty: ignore[not-callable]
    left.defaults = {field: row}
    torch.testing.assert_close(solver_arrays([name], data, {}, cpu)[name], torch.tensor(gives))


def test_a_map_of_the_whole_series_fills_a_channel_per_image() -> None:
    meta = {"outputs": [("temperature", "float32", "degC")]}
    data = SimpleNamespace(quantitative=SimpleNamespace(target_maps=["temperature"]))
    outputs = {"temperature": torch.ones(2, 3, 4, 4), "valid": torch.zeros(2, 4, 4)}
    assert torch.isnan(target_map_stack(outputs, data, meta)).all()
    assert target_map_stack(outputs, data, meta).shape == (2, 3, 4, 4)


def _flip_angle_data(*maps: str) -> SimpleNamespace:
    scan = SimpleNamespace(enabled=True, source="yaml_inline", defaults={"FA": [5.0, 15.0, 30.0]})
    return _data(acquisition_metadata=scan, quantitative=SimpleNamespace(input_maps=list(maps)))


def test_the_owners_units_are_the_library_s() -> None:
    solvers = pytest.importorskip("spectramr_io.solvers")
    for method in solvers.list_solvers():
        for name, spec in solvers.solver_meta(method)["arrays"].items():
            if name in ARRAY_OWNERS:
                assert ARRAY_OWNERS[name].unit == spec["unit"], (method, name)


def test_a_declared_input_map_is_collected_beside_the_required_arrays() -> None:
    assert arrays_to_collect(("flip_angle",), _flip_angle_data("b1")) == ("flip_angle", "b1")
    assert arrays_to_collect(("flip_angle", "t1"), _flip_angle_data("t1")) == ("flip_angle", "t1")


def test_planted_an_input_map_of_another_layout_raises() -> None:
    for batch in ({}, {"input_map_b1": torch.ones(1, 1, 4, 4, 2)}):
        with pytest.raises(ValueError, match="input_map_b1"):
            solver_arrays(["b1"], _flip_angle_data("b1"), batch, torch.device("cpu"))


def _spoiled(t1: torch.Tensor, angles: torch.Tensor, tr: float) -> torch.Tensor:
    e1, fa = torch.exp(-tr / t1), torch.deg2rad(angles)
    return torch.sin(fa) * (1 - e1) / (1 - e1 * torch.cos(fa))


def test_the_b1_map_reaches_the_fit_and_an_unmeasured_voxel_is_invalid() -> None:
    solvers = pytest.importorskip("spectramr_io.solvers")
    data, angles = _flip_angle_data("b1"), torch.tensor([5.0, 15.0, 30.0])
    b1 = torch.tensor([0.8, 1.0, 1.2, 0.0]).view(1, 1, 2, 2)
    images = _spoiled(torch.tensor(900.0), angles.view(1, 3, 1, 1) * b1.clamp(min=0.5), 15.0)
    names = arrays_to_collect(("flip_angle",), data)
    arrays = solver_arrays(names, data, {"input_map_b1": b1}, torch.device("cpu"))
    out = solvers.solve("t1_vfa", images.to(torch.complex64), arrays=arrays, tr=15.0).outputs
    assert out["valid"].flatten().tolist() == [1, 1, 1, 0]
    torch.testing.assert_close(out["t1"].flatten()[:3], torch.full((3,), 900.0), rtol=1e-3, atol=0)


def test_despot2_gets_its_t1_map_through_the_same_route() -> None:
    solvers = pytest.importorskip("spectramr_io.solvers")
    data, angles = _flip_angle_data("t1"), torch.tensor([5.0, 15.0, 30.0])
    t1, t2, tr = torch.tensor([800.0, 1200.0]).view(1, 1, 1, 2), 60.0, 5.0
    e1, e2, fa = torch.exp(-tr / t1), torch.exp(torch.tensor(-tr / t2)), torch.deg2rad(angles)
    fa = fa.view(1, 3, 1, 1)
    images = torch.sin(fa) * (1 - e1) / (1 - e1 * e2 - (e1 - e2) * torch.cos(fa))
    names = arrays_to_collect(("flip_angle", "t1"), data)
    arrays = solver_arrays(names, data, {"input_map_t1": t1}, torch.device("cpu"))
    out = solvers.solve(
        "despot2", images.to(torch.complex64), arrays=arrays, tr=tr, noise_sigma=1e-6
    ).outputs
    torch.testing.assert_close(out["t2"].flatten(), torch.full((2,), t2), rtol=1e-2, atol=0)
