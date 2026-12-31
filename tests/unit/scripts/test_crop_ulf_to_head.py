"""The head crop of the ``ulf_paired`` preprocessing: one window per grid, voxels unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from scripts.data import crop_ulf_to_head as crop

HF = "Data/3T_data/sub-0001/anat/sub-0001_acq-highres_T1w.nii.gz"
ULF = "Data/64mT_data/sub-0001/ses-01/anat/sub-0001_ses-01_run-1_T1w.nii.gz"
LESION = "ms/lesions/sub-0001.nii.gz"
AFFINE = np.diag([-1.0, -1.0, 1.0, 1.0])
AFFINE[:3, 3] = (100, 120, -60)


def _head(lo=(40, 30, 50), hi=(200, 230, 90)) -> np.ndarray:
    volume = np.zeros((240, 256, 128), np.float32)
    volume[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))] = 100
    return volume


def _save(root: Path, name: str, data: np.ndarray) -> None:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, AFFINE), root / name)


def test_a_pair_is_cut_to_one_window_and_keeps_its_voxels(tmp_path: Path) -> None:
    ulf = np.random.default_rng(0).random((240, 256, 128), np.float32)
    _save(tmp_path / "a", HF, _head())
    _save(tmp_path / "a", ULF, ulf)
    (tmp_path / "a" / "note.json").write_text("{}")
    crop.main(["--src", str(tmp_path / "a"), "--out", str(tmp_path / "b")])
    hf, low = nib.load(tmp_path / "b" / HF), nib.load(tmp_path / "b" / ULF)
    assert hf.shape == low.shape == (192, 224, 40)
    assert (np.asarray(hf.dataobj).max(axis=(0, 1)) > 0).all()  # no blank slice
    assert np.asarray(hf.dataobj).sum() == _head().sum()  # and none of the head lost
    np.testing.assert_allclose(hf.affine, low.affine)
    start = np.linalg.inv(AFFINE) @ low.affine @ [0, 0, 0, 1]
    a, b, c = start[:3].round().astype(int)
    np.testing.assert_array_equal(
        np.asarray(low.dataobj), ulf[a : a + 192, b : b + 224, c : c + 40]
    )
    assert (tmp_path / "b" / "note.json").is_file()


def test_a_lesion_tree_takes_the_windows_of_the_healthy_one(tmp_path: Path) -> None:
    _save(tmp_path / "a", HF, _head())
    crop.main(["--src", str(tmp_path / "a"), "--out", str(tmp_path / "b")])
    _save(tmp_path / "l", LESION, _head((90, 90, 60), (99, 99, 66)))
    windows = str(tmp_path / "b" / "crop.json")
    crop.main(["--src", str(tmp_path / "l"), "--out", str(tmp_path / "m"), "--windows", windows])
    assert nib.load(tmp_path / "m" / LESION).shape == (192, 224, 40)
    doc = json.loads((tmp_path / "b" / "crop.json").read_text())
    (tmp_path / "none.json").write_text(json.dumps({**doc, "windows": {}}))
    with pytest.raises(SystemExit, match="no window"):
        crop.main(["--src", str(tmp_path / "l"), "--out", str(tmp_path / "n"),
                   "--windows", str(tmp_path / "none.json")])  # fmt: skip


def test_a_head_wider_than_the_window_is_refused() -> None:
    with pytest.raises(ValueError, match="axis 0"):
        crop.window_of([[(10, 210), (30, 230), (0, 40)]], (240, 256, 128))


def test_the_depth_is_what_every_scan_shows() -> None:
    t1w, flair = [(20, 180), (30, 230), (10, 100)], [(20, 180), (30, 230), (14, 96)]
    assert crop.window_of([t1w, flair], (240, 256, 128))[2] == [14, 96]
    with pytest.raises(ValueError, match="no slice"):
        crop.window_of([t1w, [*flair[:2], (110, 120)]], (240, 256, 128))


def test_a_blank_volume_is_refused() -> None:
    with pytest.raises(ValueError, match="blank"):
        crop.head_box(np.zeros((32, 32, 32), np.float32))


def test_the_source_tree_is_never_written_into(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="outside"):
        crop.main(["--src", str(tmp_path), "--out", str(tmp_path / "b")])
