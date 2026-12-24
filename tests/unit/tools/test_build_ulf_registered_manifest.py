"""``tools/manifest/build_ulf_registered_manifest.py`` pairs one subject and contrast on one grid."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from spectramr.data.index.manifest_v1 import read_v1

pytestmark = pytest.mark.unit

TOOL = (
    Path(__file__).resolve().parents[3] / "tools" / "manifest" / "build_ulf_registered_manifest.py"
)


def _tool():
    spec = importlib.util.spec_from_file_location("build_ulf_registered_manifest", TOOL)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _volume(root: Path, subject: str, name: str, *, shape=(4, 4, 2), shift: float = 0.0) -> None:
    (root / subject).mkdir(parents=True, exist_ok=True)
    affine = np.eye(4)
    affine[0, 3] = shift
    nib.save(nib.Nifti1Image(np.ones(shape, np.float32), affine), root / subject / name)


def test_pairs_are_written_and_an_unpaired_input_is_left_out(tmp_path: Path) -> None:
    root, out = tmp_path / "d", tmp_path / "m.json"
    for side in ("ulf", "hf"):
        _volume(root, "sub-01", f"sub-01_T1w_{side}.nii.gz")
        _volume(root, "sub-01", f"sub-01_ADC_{side}.nii.gz")
    _volume(root, "sub-02", "sub-02_T1w_ulf.nii.gz")
    assert _tool().main(["--root", str(root), "--out", str(out)]) == 0
    records = read_v1(out, knob="test").records
    assert [(r["subject_id"], r["contrast"], r["target_contrast"]) for r in records] == [
        ("sub-01", "ADC_64mT", "acq-highres_ADC_3T"),
        ("sub-01", "T1w_64mT", "acq-highres_T1w_3T"),
    ]
    with pytest.raises(SystemExit, match="exists"):
        _tool().main(["--root", str(root), "--out", str(out)])


@pytest.mark.parametrize("bad", [{"shape": (4, 4, 3)}, {"shift": 5.0}])
def test_a_pair_on_two_grids_is_refused(tmp_path: Path, bad: dict) -> None:
    _volume(tmp_path, "sub-01", "sub-01_T1w_ulf.nii.gz", **bad)
    _volume(tmp_path, "sub-01", "sub-01_T1w_hf.nii.gz")
    with pytest.raises(ValueError, match="not on one grid"):
        _tool().registered_pairs(tmp_path)


def test_a_target_in_another_subjects_directory_or_without_an_input_is_refused(
    tmp_path: Path,
) -> None:
    _volume(tmp_path, "sub-01", "sub-01_T1w_hf.nii.gz")
    with pytest.raises(ValueError, match="no registered 64 mT volume"):
        _tool().registered_pairs(tmp_path)
    (tmp_path / "sub-01").rename(tmp_path / "sub-02")
    with pytest.raises(ValueError, match="one subject and contrast"):
        _tool().registered_pairs(tmp_path)
