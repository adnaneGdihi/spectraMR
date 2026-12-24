"""The loader's chi item: the NaN region of the field map becomes ``mask``, no NaN in ``input``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import QuantitativeConfigSchema

nib = pytest.importorskip("nibabel", reason="chi loader NOT TESTED: nibabel is missing")
plane_mod = pytest.importorskip("spectramr.data.plane.datasets.quantitative", exc_type=ImportError)

_SHAPE = (6, 5, 4)


def _config() -> QuantitativeConfigSchema:
    return QuantitativeConfigSchema(
        enabled=True,
        target_maps=["chi"],
        input_source="contrasts",
        voxel_size_mm=(1.0, 1.0, 1.0),
        field_direction=(0.0, 0.0, 1.0),
    )


def _record(root: Path, field: np.ndarray, **changes) -> dict:
    paths = {}
    for name, data in (("field", field), ("chi", np.where(np.isfinite(field), 0.5, np.nan))):
        paths[name] = str(root / f"{name}.nii.gz")
        nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), paths[name])
    record = {
        "subject_id": "vol7",
        "file_id": "vol7",
        "input_paths": [paths["field"]],
        "map_paths": {"chi": paths["chi"]},
        "voxel_size_mm": [1.0, 1.0, 1.0],
        "field_direction": [0.0, 0.0, 1.0],
    }
    return {**record, **changes}


def _field() -> np.ndarray:
    field = np.arange(120, dtype=np.float32).reshape(_SHAPE)
    field[0] = np.nan
    return field


def test_the_item_holds_a_mask_and_a_finite_field(tmp_path) -> None:
    field = _field()
    dataset = plane_mod.QuantitativeMapDataset([_record(tmp_path, field)], _config())
    item = dataset[0]
    region = torch.from_numpy(np.isfinite(field))[None]
    assert torch.equal(item["mask"].data.bool(), region)
    assert torch.equal(item["input"].data, torch.from_numpy(np.nan_to_num(field))[None])
    assert torch.equal(torch.isfinite(item["target"].data), region)
    assert set(dataset.dry_iter()[0]) == set(item)


def test_planted_a_volume_without_a_finite_field_is_refused_by_name(tmp_path) -> None:
    empty = np.full(_SHAPE, np.nan)
    dataset = plane_mod.QuantitativeMapDataset([_record(tmp_path, empty)], _config())
    with pytest.raises(ValueError, match=r"'vol7'.*no finite voxel"):
        dataset[0]


def test_planted_a_record_with_another_field_direction(tmp_path) -> None:
    record = _record(tmp_path, _field(), field_direction=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="field_direction"):
        plane_mod.QuantitativeMapDataset([record], _config())


def test_a_records_magnitude_is_served_beside_the_field(tmp_path) -> None:
    path = str(tmp_path / "magnitude.nii.gz")
    weight = np.arange(120, dtype=np.float32).reshape(_SHAPE)
    nib.save(nib.Nifti1Image(weight, np.eye(4)), path)
    record = _record(tmp_path, _field(), magnitude_path=path)
    dataset = plane_mod.QuantitativeMapDataset([record], _config())
    item = dataset[0]
    assert torch.equal(item["magnitude"].data, torch.from_numpy(weight)[None])
    assert set(dataset.dry_iter()[0]) == set(item) - {"magnitude_path"}
    other = plane_mod.QuantitativeMapDataset([_record(tmp_path, _field())], _config())
    assert other.digest != dataset.digest
