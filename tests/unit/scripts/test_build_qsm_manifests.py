"""``scripts/data/build_qsm_manifests.py`` on a synthetic head: values, region, field axis."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel", reason="QSM builder NOT TESTED: nibabel is missing")

_PATH = Path(__file__).resolve().parents[3] / "scripts/data/build_qsm_manifests.py"
_SPEC = importlib.util.spec_from_file_location("build_qsm", _PATH)
assert _SPEC and _SPEC.loader
qsm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qsm)

_VOXEL = (1.0, 1.0, 2.0)
_VOLUME = qsm.Volume("v", "field.nii", "mask.nii", "chi.nii", 10.0)


def _write(root: Path, *, axis: int = 2, mask_value: float = 1.0) -> np.ndarray:
    """A head whose field map, in tenths of a ppm, has B0 along ``axis``."""
    rng = np.random.default_rng(0)
    mask = np.zeros((16, 18, 12), np.float32)
    mask[3:13, 3:15, 2:10] = mask_value
    chi = np.where(mask > 0, rng.standard_normal(mask.shape), 0.0).astype(np.float32)
    field = 10.0 * qsm.dipole_field(chi, _VOXEL, axis).astype(np.float32)
    for name, data in (("field", field), ("mask", mask), ("chi", chi)):
        nib.save(nib.Nifti1Image(data, np.diag([*_VOXEL, 1.0])), root / f"{name}.nii")
    return mask > 0


def test_the_record_and_its_volumes(tmp_path) -> None:
    region = _write(tmp_path)
    record = qsm.build_record(_VOLUME, tmp_path, tmp_path / "out")
    assert record["voxel_size_mm"] == list(_VOXEL) and record["field_direction"] == [0, 0, 1]
    assert record["region_voxels"] == region.sum()
    field = nib.load(record["input_paths"][0]).get_fdata()
    chi = nib.load(record["map_paths"]["chi"]).get_fdata()
    for data in (field, chi):
        assert np.array_equal(np.isfinite(data), region)
    raw = nib.load(tmp_path / "field.nii").get_fdata()
    assert np.allclose(field[region], raw[region] / 10.0, rtol=1e-6)


@pytest.mark.parametrize("axis", [0, 1])
def test_planted_a_field_along_another_axis_than_declared(tmp_path, axis) -> None:
    _write(tmp_path, axis=axis)
    with pytest.raises(ValueError, match="v: B0 is declared along axis 2"):
        qsm.build_record(_VOLUME, tmp_path, tmp_path / "out")


def test_planted_a_volume_without_a_region(tmp_path) -> None:
    _write(tmp_path, mask_value=0.0)
    with pytest.raises(ValueError, match="v: no voxel"):
        qsm.build_record(_VOLUME, tmp_path, tmp_path / "out")


def test_echo_magnitudes_become_one_weight_volume_under_the_anatomys_id(tmp_path) -> None:
    region = _write(tmp_path)
    echoes = np.stack([np.full(region.shape, 3.0), np.full(region.shape, 4.0)], axis=3)
    nib.save(nib.Nifti1Image(echoes.astype(np.float32), np.eye(4)), tmp_path / "mag.nii")
    volume = _VOLUME._replace(magnitude="mag.nii", group="head")
    record = qsm.build_record(volume, tmp_path, tmp_path / "out")
    assert record["subject_id"] == "head" and record["file_id"] == "v"
    weight = nib.load(record["magnitude_path"]).get_fdata()
    assert np.allclose(weight[region], 5.0) and not weight[~region].any()
