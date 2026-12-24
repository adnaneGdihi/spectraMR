"""The index of slices sampled off the grid, and the geometry it refuses."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.index.manifest_v1 import write_v1
from spectramr.data.index.noncartesian_index import build_noncartesian_index, read_geometry
from tests.unit.data._noncartesian_slice import write_slices


def test_a_record_names_all_files_of_its_slice(tmp_path) -> None:
    records = build_noncartesian_index(write_slices(tmp_path))
    assert [r["file_id"] for r in records] == ["s0_samples", "s1_samples"]
    trajectory, density = read_geometry(records[0])
    assert trajectory.shape == (2, 48 * 64) and density.shape == (48 * 64,)


def test_an_absent_path_and_a_record_without_maps_raise(tmp_path) -> None:
    with pytest.raises(ValueError, match=r"set data\.source\.index_path"):
        build_noncartesian_index(None)
    root = tmp_path / "bare"
    write_slices(root)
    row = {"path": "s0/s0_samples.npy", "target_path": "s0/reference.npy", "subject_id": "a"}
    row |= {"contrast": "a", "target_contrast": "a", "pairing_status": "paired"}
    manifest = write_v1("manifest_from_pairs", root, "npy_slices", [row], root / "bare.json")
    with pytest.raises(ValueError, match="no 'sensitivity_path'"):
        build_noncartesian_index(manifest)


@pytest.mark.parametrize(
    ("stem", "change", "says"),
    [
        ("trajectory_rad_per_voxel", lambda a: a / (2 * np.pi), "cycles per voxel"),
        ("trajectory_rad_per_voxel", lambda a: a * 2, r"\[-pi, pi\]"),
        ("trajectory_rad_per_voxel", lambda a: a * np.nan, r"\[-pi, pi\]"),
        ("trajectory_rad_per_voxel", lambda a: a.T, r"is \(2, M\)"),
        ("density", lambda a: a[:-1], "weights for"),
        ("density", lambda a: -a, "not negative"),
        ("density", lambda a: a * 0, "not all zero"),
        ("density", lambda a: a * np.nan, "finite"),
    ],
)
def test_planted_a_wrong_geometry_is_refused(tmp_path, stem, change, says) -> None:
    [record] = build_noncartesian_index(write_slices(tmp_path, count=1))
    path = tmp_path / "s0" / f"{stem}.npy"
    np.save(path, change(np.load(path)))
    with pytest.raises(ValueError, match=says):
        read_geometry(record)
