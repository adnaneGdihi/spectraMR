"""Per-record b-values and input maps: from the manifest record to the item the dataset serves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import QuantitativeConfigSchema
from spectramr.data.index.quantitative_records import input_map_paths, phase_paths, with_phase

_ADC = 1.0e-3


def _dataset(root: Path, b_values: list[float]):
    module = pytest.importorskip("spectramr.data.plane.datasets.quantitative", exc_type=ImportError)
    paths = []
    for i, b in enumerate([0.0, 1000.0]):
        paths.append(str(root / f"run-{i}.npy"))
        np.save(paths[-1], np.full((4, 3, 2), 100.0 * np.exp(-b * _ADC), np.float32))
    np.save(root / "adc.npy", np.full((4, 3, 2), _ADC, np.float32))
    record = {
        "subject_id": "s",
        "input_paths": paths,
        "map_paths": {"adc": str(root / "adc.npy")},
        "b_values": b_values,
    }
    config = QuantitativeConfigSchema(enabled=True, target_maps=["adc"], input_source="contrasts")
    return module.QuantitativeMapDataset(index=[record], quantitative_config=config)


def test_a_planted_decay_is_recovered_from_the_served_volumes_and_b_values(tmp_path: Path) -> None:
    item = _dataset(tmp_path, [0.0, 1000.0])[0]
    b, signal = item["b_values"], item["input"].data
    assert b.tolist() == [0.0, 1000.0]
    fitted = torch.log(signal[0] / signal[1]) / (b[1] - b[0])
    torch.testing.assert_close(fitted, item["target"].data[0].to(fitted), rtol=1e-4, atol=0.0)


def test_the_digest_covers_the_b_values(tmp_path: Path) -> None:
    assert _dataset(tmp_path, [0.0, 1000.0]).digest != _dataset(tmp_path, [0.0, 900.0]).digest


def test_planted_a_count_that_is_not_the_volume_count_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lists 3 b_values for 2 input volumes"):
        _dataset(tmp_path, [0.0, 500.0, 1000.0])[0]


def test_the_phase_makes_real_and_imaginary_channels_in_turn() -> None:
    images = torch.polar(1 + torch.rand(2, 4, 3, 2), 6 * torch.rand(2, 4, 3, 2) - 3)
    joined = with_phase(images.abs(), images.angle(), "s")
    assert joined.shape == (4, 4, 3, 2) and joined.dtype == torch.float32
    torch.testing.assert_close(joined[2], images[1].real)
    torch.testing.assert_close(joined[3], images[1].imag)


def test_planted_a_phase_in_degrees_or_of_another_grid() -> None:
    size = torch.ones(1, 2, 2, 1)
    with pytest.raises(ValueError, match="store it in radians"):
        with_phase(size, 180 * size, "s")
    with pytest.raises(ValueError, match="has shape"):
        with_phase(size, torch.ones(1, 2, 3, 1), "s")


def test_planted_a_record_without_a_phase_per_image() -> None:
    record = {"subject_id": "s", "input_paths": ["a", "b"], "phase_paths": ["c"]}
    assert phase_paths(record, "magnitude") == []
    with pytest.raises(ValueError, match="1 phase_paths for 2 input_paths"):
        phase_paths(record, "complex")


def _flip_angle_dataset(
    root: Path, b1: np.ndarray, *, named: bool = True, affines: dict[str, np.ndarray] | None = None
):
    module = pytest.importorskip("spectramr.data.plane.datasets.quantitative", exc_type=ImportError)
    nib = pytest.importorskip("nibabel", reason="input maps NOT TESTED: nibabel is missing")
    grid = (4, 3, 2)
    volumes = {"fa-1": np.ones(grid), "fa-2": np.full(grid, 2.0), "t1": np.full(grid, 900.0)}
    paths = {}
    for name, data in {**volumes, "b1": b1}.items():
        paths[name] = str(root / f"{name}.nii.gz")
        affine = (affines or {}).get(name, np.eye(4))
        nib.save(nib.Nifti1Image(data.astype(np.float32), affine), paths[name])
    record = {
        "subject_id": "s",
        "input_paths": [paths["fa-1"], paths["fa-2"]],
        "map_paths": {"t1": paths["t1"], **({"b1": paths["b1"]} if named else {})},
    }
    config = QuantitativeConfigSchema(
        enabled=True, target_maps=["t1"], input_maps=["b1"], input_source="contrasts"
    )
    return module.QuantitativeMapDataset(index=[record], quantitative_config=config)


def test_an_input_map_is_served_with_zero_where_nothing_was_measured(tmp_path: Path) -> None:
    b1 = np.linspace(0.8, 1.2, 24, dtype=np.float32).reshape(4, 3, 2)
    b1[0, 0, 0] = np.nan
    dataset = _flip_angle_dataset(tmp_path, b1)
    item = dataset[0]
    torch.testing.assert_close(item["input_map_b1"].data[0], torch.from_numpy(np.nan_to_num(b1)))
    assert item["target"].data.unique().tolist() == [900.0]
    assert set(dataset.dry_iter()[0]) == set(item)


def test_planted_a_record_without_the_declared_input_map(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match=r"'s' has no map_paths\.b1"):
        _flip_angle_dataset(tmp_path, np.ones((4, 3, 2)), named=False)


def test_planted_an_input_map_on_another_grid(tmp_path: Path) -> None:
    dataset = _flip_angle_dataset(tmp_path, np.ones((2, 3, 2)))
    with pytest.raises(ValueError, match="put both on one grid"):
        dataset[0]


def test_the_record_names_the_file_of_each_input_map() -> None:
    record = {"subject_id": "s", "map_paths": {"b1": "a.nii", "t1": "t.nii"}}
    assert input_map_paths(record, ["b1"]) == {"input_map_b1": "a.nii"}
    assert input_map_paths(record, []) == {}


@pytest.mark.parametrize("name", ["b1", "t1", "fa-2"])
def test_planted_a_mirrored_map_whose_header_says_so(tmp_path: Path, name: str) -> None:
    mirrored = np.diag([-1.0, 1.0, 1.0, 1.0])
    mirrored[0, 3] = 3.0
    dataset = _flip_angle_dataset(tmp_path, np.ones((4, 3, 2)), affines={name: mirrored})
    with pytest.raises(ValueError, match=r"is not on the grid of .*fa-1"):
        dataset[0]


def test_header_rounding_is_not_another_grid(tmp_path: Path) -> None:
    rounded = np.eye(4) + 1e-4
    rounded[3] = [0.0, 0.0, 0.0, 1.0]
    dataset = _flip_angle_dataset(tmp_path, np.ones((4, 3, 2)), affines={"b1": rounded})
    assert dataset[0]["input_map_b1"].data.shape == (1, 4, 3, 2)


def test_the_digest_covers_the_input_map_file(tmp_path: Path) -> None:
    dataset = _flip_angle_dataset(tmp_path, np.ones((4, 3, 2)))
    [record] = dataset.index
    other = {**record, "map_paths": {**record["map_paths"], "b1": str(tmp_path / "other.nii.gz")}}
    moved = type(dataset)(index=[other], quantitative_config=dataset.config)
    assert moved.digest != dataset.digest
