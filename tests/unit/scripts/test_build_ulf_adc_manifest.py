"""``scripts/data/build_ulf_adc_manifest.py`` on a synthetic copy of the dataset's layout."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

nib = pytest.importorskip("nibabel", reason="ULF ADC builder NOT TESTED: nibabel is missing")

_PATH = Path(__file__).resolve().parents[3] / "scripts/data/build_ulf_adc_manifest.py"
_SPEC = importlib.util.spec_from_file_location("build_ulf_adc", _PATH)
assert _SPEC and _SPEC.loader
ulf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ulf)

_SLOPE = 2.0e-6
_SHAPE = (16, 16, 4)
_HEAD = (slice(3, 13), slice(3, 13), slice(None))


def _mapping(slope: float, unit: str, intercept: float = 0.0) -> dict[str, Any]:
    return {
        "RealWorldValueSlope": slope,
        "RealWorldValueIntercept": intercept,
        "RealWorldValueLastValueMapped": 4095,
        "MeasurementUnitsCodeSequence": [{"CodeValue": unit}],
    }


def _volumes() -> dict[str, np.ndarray]:
    """Stored integers of a uniform head: ADC 500 steps, b = 1000 from it."""
    volumes = {k: np.zeros(_SHAPE) for k in ("run-1_dwi", "run-2_dwi", "adc")}
    volumes["run-1_dwi"][_HEAD] = 1000
    volumes["run-2_dwi"][_HEAD] = np.rint(1000 * np.exp(-1.0))
    volumes["adc"][_HEAD] = 500
    return volumes


def _write(
    root: Path,
    subject: str = "sub-0001",
    *,
    volumes: dict[str, np.ndarray] | None = None,
    sidecar: dict[str, dict[str, Any]] | None = None,
    bval: str = "1000.0",
    affine: np.ndarray | None = None,
) -> Path:
    folder = root / subject
    (folder / "dwi").mkdir(parents=True)
    base = {
        "run-1_dwi": {
            "DiffusionBValue": 0.0,
            "RealWorldValueMappingSequence": [_mapping(1.5, "1")],
        },
        "run-2_dwi": {
            "DiffusionBValue": 1000.0,
            "RealWorldValueMappingSequence": [_mapping(1.5, "1")],
        },
        "adc": {"RealWorldValueMappingSequence": [_mapping(_SLOPE, "mm2/s")]},
    }
    for name, volume in (volumes or _volumes()).items():
        stem = folder / "dwi" / f"{subject}_acq-lowres_{name}"
        grid = affine if affine is not None and name == "run-2_dwi" else np.eye(4)
        image = nib.Nifti1Image(volume, grid)
        image.header.set_data_dtype(np.uint16)  # nibabel then picks a 16-bit scale, as shipped
        nib.save(image, f"{stem}.nii.gz")
        Path(f"{stem}.json").write_text(json.dumps({**base[name], **(sidecar or {}).get(name, {})}))
    dwi = folder / "dwi"
    (dwi / f"{subject}_acq-lowres_run-1_dwi.bval").write_text("0.0\n")
    (dwi / f"{subject}_acq-lowres_run-2_dwi.bval").write_text(bval + "\n")
    return folder


def _reference(record: dict[str, Any]) -> np.ndarray:
    return np.asarray(nib.load(record["map_paths"]["adc"]).dataobj)


def test_the_map_is_written_in_mm2_per_s_inside_the_head_only(tmp_path: Path) -> None:
    record = ulf.build_subject(_write(tmp_path / "src"), tmp_path / "out")
    reference = _reference(record)
    head = np.zeros(_SHAPE, bool)
    head[_HEAD] = True
    known = np.isfinite(reference)
    np.testing.assert_allclose(reference[known], 500 * _SLOPE, rtol=1e-3)
    # The opening takes the 4 corners of the 10 x 10 head, and its rim where the volume ends.
    assert not known[~head].any() and known.sum() == record["brain_voxels"] == 2 * 96 + 2 * 64
    assert record["b_values"] == [0.0, 1000.0]
    assert [Path(p).name[-16:] for p in record["input_paths"]] == [
        "run-1_dwi.nii.gz",
        "run-2_dwi.nii.gz",
    ]


def test_scanner_zeros_and_defaced_voxels_leave_the_reference_and_are_counted(
    tmp_path: Path,
) -> None:
    volumes = _volumes()
    volumes["adc"][5, 5, 1] = 0
    volumes["run-2_dwi"][8, 8, 2] = 183.4  # half of the stored 368, as a soft mask leaves it
    record = ulf.build_subject(_write(tmp_path / "src", volumes=volumes), tmp_path / "out")
    reference = _reference(record)
    assert np.isnan(reference[5, 5, 1]) and np.isnan(reference[8, 8, 2])
    assert record["brain_voxels_scanner_left_out"] == 1
    assert record["brain_voxels_changed_by_defacing"] == 1


@pytest.mark.parametrize(
    ("planted", "says"),
    [
        ({"bval": "2000"}, "DICOM DiffusionBValue"),
        (
            {"sidecar": {"adc": {"RealWorldValueMappingSequence": [_mapping(_SLOPE, "um2/ms")]}}},
            "um2/ms",
        ),
        (
            {"sidecar": {"adc": {"RealWorldValueMappingSequence": [_mapping(1.0, "mm2/s", 5.0)]}}},
            "intercept 5",
        ),
        (
            {"sidecar": {"run-2_dwi": {"RealWorldValueMappingSequence": [_mapping(1.7, "1")]}}},
            "different scales",
        ),
        ({"affine": np.diag([1.1, 1.0, 1.0, 1.0])}, "not on the grid"),
        ({"volumes": {**_volumes(), "adc": 20.0 * _volumes()["adc"]}}, "not stored values"),
    ],
)
def test_planted_a_file_that_contradicts_the_arm_raises(tmp_path, planted, says) -> None:
    with pytest.raises(ValueError, match=says):
        ulf.build_subject(_write(tmp_path / "src", **planted), tmp_path / "out")


def test_main_leaves_the_named_subjects_out(tmp_path: Path, capsys) -> None:
    _write(tmp_path / "src")
    (tmp_path / "src/sub-0047").mkdir()
    out = ["--out", str(tmp_path / "out"), "--manifests", str(tmp_path / "m")]
    ulf.main(["--source", str(tmp_path / "src"), *out])
    [record] = json.loads((tmp_path / "m/ulf_3t_adc.json").read_text())
    assert record["subject_id"] == "ulf_3t_sub-0001"
    assert "sub-0047 left out" in capsys.readouterr().out
