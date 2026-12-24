"""``scripts/data/build_flip_angle_manifests.py`` on small files with known values."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel", reason="flip-angle builder NOT TESTED: nibabel is missing")

_PATH = Path(__file__).resolve().parents[3] / "scripts/data/build_flip_angle_manifests.py"
_SPEC = importlib.util.spec_from_file_location("build_flip_angle", _PATH)
assert _SPEC and _SPEC.loader
build = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build)


def _save(root: Path, name: str, data: np.ndarray, **card: float) -> None:
    path = root / f"{name}.nii.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), path)
    if card:
        path.with_name(path.name.replace(".nii.gz", ".json")).write_text(json.dumps(card))


def _volume(record: dict, name: str) -> np.ndarray:
    return nib.load(record["map_paths"][name]).get_fdata()


def test_the_vfa_set_is_converted_to_ms_and_ratio_and_limited_to_the_brain(tmp_path) -> None:
    root = tmp_path / "qmrlab_demo/extracted/ds-VFA"
    brain = np.ones((4, 4))
    brain[0] = 0
    for i, angle in ((1, 3), (2, 20)):
        card = {"FlipAngle": angle, "RepetitionTime": 0.015}
        _save(root, f"sub-01/anat/sub-01_flip-0{i}_VFA", np.full((4, 4), i), **card)
    fitted = "derivatives/qMRLab/sub-01/anat/sub-01_desc-b1corrected_T1map"
    _save(root, fitted, np.full((4, 4), 1.25))
    _save(root, "sub-01/anat/sub-01_label-brain", brain)
    _save(root, "sub-01/fmap/sub-01_TB1map", np.full((4, 4), 95.0))
    record = build.build_set("qmrlab_vfa", tmp_path, tmp_path / "out")
    assert record["flip_angle_deg"] == [3.0, 20.0] and record["repetition_time_ms"] == 15.0
    assert record["reference_voxels"] == 12
    t1 = _volume(record, "t1")
    assert t1.shape == (4, 4, 1) and np.isnan(t1[0]).all() and np.allclose(t1[1:], 1250.0)
    assert np.allclose(_volume(record, "b1"), 0.95)
    assert [nib.load(p).get_fdata().max() for p in record["input_paths"]] == [1.0, 2.0]


def _double_angle(root: Path, second: float) -> None:
    images = np.full((8, 8), 100.0), np.full((8, 8), 80.0)
    images[0][:4], images[1][:4] = 1.0, 1.0
    images[1][7, 7] = 300.0
    folder = root / "qmrlab_demo/extracted/ds-TB1DAM"
    for i, (image, angle) in enumerate(zip(images, (60.0, second), strict=True), 1):
        _save(folder, f"sub-01/fmap/sub-01_flip-0{i}_TB1DAM", image, FlipAngle=angle)
    _save(folder, "derivatives/qMRLab/sub-01/fmap/sub-01_TB1map", np.full((8, 8), 110.0))


def test_a_b1_reference_holds_the_object_where_an_angle_exists(tmp_path) -> None:
    _double_angle(tmp_path, 120.0)
    record = build.build_set("qmrlab_dam", tmp_path, tmp_path / "out")
    b1 = _volume(record, "b1")[..., 0]
    assert np.isnan(b1[:4]).all() and np.isnan(b1[7, 7])
    assert record["reference_voxels"] == 31 and record["dropped_reference_voxels"] == 1
    assert np.allclose(b1[np.isfinite(b1)], 1.1)
    assert record["noise_sigma"] == round(1.0 / 1.1774, 2)


def test_planted_angles_that_are_not_a_double(tmp_path) -> None:
    _double_angle(tmp_path, 110.0)
    with pytest.raises(ValueError, match="needs a and 2a"):
        build.build_set("qmrlab_dam", tmp_path, tmp_path / "out")


def test_planted_a_reference_on_another_grid_and_an_empty_reference(tmp_path) -> None:
    folder = tmp_path / "a"
    folder.mkdir()
    for name, affine in (("a", np.eye(4)), ("b", np.diag([-1.0, 1.0, 1.0, 1.0]))):
        nib.save(nib.Nifti1Image(np.ones((2, 2), np.float32), affine), folder / f"{name}.nii.gz")
    with pytest.raises(ValueError, match="not on the grid"):
        build._one_affine([folder / "a.nii.gz", folder / "b.nii.gz"])
    empty = {"images": np.ones((1, 2, 2, 1)), "maps": {"t1": np.full((2, 2, 1), np.nan)}}
    build.SETS["empty"] = lambda source: {**empty, "affine": np.eye(4)}
    try:
        with pytest.raises(ValueError, match="no voxel left"):
            build.build_set("empty", tmp_path, tmp_path / "out")
    finally:
        del build.SETS["empty"]


def _discs(*discs: tuple[int, int, float]) -> np.ndarray:
    """T1 of water (3400 ms) with discs of radius 10 around ``(row, column)``, noise of 200 ms."""
    rows, columns = np.mgrid[:128, :128]
    t1 = np.full((128, 128), 3400.0)
    for row, column, value in discs:
        t1[(rows - row) ** 2 + (columns - column) ** 2 <= 100] = value
    return t1 + np.random.default_rng(0).normal(0.0, 200.0, t1.shape)


def test_spheres_are_scored_whole_and_inside_their_edge() -> None:
    t1 = _discs((30, 30, 1000.0), (30, 90, 2000.0))
    t1[80:100, 20:100] = 1000.0  # a rectangle, not a sphere
    found = build.sphere_interiors(t1, np.ones_like(t1, bool), 100.0, 2100.0)
    assert [round(median, -2) for median, _ in found] == [1000.0, 2000.0]
    rows, columns = np.mgrid[:128, :128]
    for (_, mask), column in zip(found, (30, 90), strict=True):
        radius = np.hypot(rows - 30, columns - column)
        assert radius[mask].max() < 9.0 and mask[radius <= 5].all()
    # Voxels above the limit stay: a sphere is in or out by its median, not voxel by voxel.
    assert (t1[found[1][1]] > 2100.0).any()


def test_planted_a_sphere_outside_the_inversion_times_is_left_out() -> None:
    t1 = _discs((30, 30, 1000.0), (30, 90, 2000.0))
    assert len(build.sphere_interiors(t1, np.ones_like(t1, bool), 100.0, 1500.0)) == 1


def test_partitions_tile_the_slab_exactly() -> None:
    thin = dict.fromkeys([-49.19, -46.19, -43.19, -40.19], 3.0)
    assert build.partitions_of(-44.69, 6.0, thin) == [-46.19, -43.19]
    for position, thickness in ((-45.5, 6.0), (-44.69, 9.0), (10.0, 6.0)):
        with pytest.raises(ValueError, match="do not cover"):
            build.partitions_of(position, thickness, thin)
