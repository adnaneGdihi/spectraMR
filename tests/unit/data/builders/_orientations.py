"""One made-up study in the axis orders its scans meet: DICOM folders, NIfTI files with rows turned
upwards as dcm2niix writes them, and NIfTI files in RAS+."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import spectramr_io as sio

from spectramr.data.readers.dicom_volumes import dicom_sources
from tests.unit.data.builders import _dicom_study as made
from tests.utils import nifti_fixture as nii

#: Axes of the DICOM item reversed in each NIfTI; the made-up slices are axial, stored left and back.
TURNS = {"dcm2niix": (1,), "ras": (0, 1)}
KINDS = ("dicom", *TURNS)


def turned(array: np.ndarray, affine: np.ndarray, axes: tuple[int, ...]):
    affine = affine.copy()
    for axis in axes:
        affine[:3, 3] += affine[:3, axis] * (array.shape[axis] - 1)
        affine[:3, axis] *= -1
    return np.flip(array, axes), affine


def as_nifti(folder: Path, out: Path, kind: str) -> Path:
    (source,) = dicom_sources(folder).values()
    echo = source.acquisition["echo_time"]  # ty: ignore[missing-union-attribute]
    array, affine = turned(made.stored(folder, echo), source.affine, TURNS[kind])  # ty: ignore[missing-union-attribute]
    out.parent.mkdir(parents=True, exist_ok=True)
    nii.save(nii.Nifti1Image(np.ascontiguousarray(array), affine), str(out))
    return out


def corpus(tmp_path: Path, kind: str, subjects: int = 4) -> str:
    """The pairs of the study as ``kind``, and the ``data`` lines that name them."""
    root, rows = tmp_path / "dicom", []
    for n in range(subjects):
        for name, echo in (("T1", 20.0), ("T2", 10.0)):
            folder = root / f"sub{n}" / name
            if not folder.exists():
                made.series(folder, 10 * n + int(echo), EchoTime=echo)
            if kind != "dicom":
                as_nifti(folder, tmp_path / kind / f"sub{n}" / f"{name}.nii.gz", kind)
        suffix = "" if kind == "dicom" else ".nii.gz"
        rows.append({
            "path": f"sub{n}/T1{suffix}", "subject_id": f"sub{n}", "contrast": "T1w",
            "target_path": f"sub{n}/T2{suffix}", "target_contrast": "T2w", "pairing_status": "paired",
        })  # fmt: skip
    out, dicom = tmp_path / f"{kind}.json", kind == "dicom"
    profile = "dicom_folders" if dicom else "flat_nifti"
    sio.manifest_from_pairs(str(tmp_path / kind), profile, rows, out=str(out))
    assert json.loads(out.read_text())["records"]
    dataset_type = "dicom" if dicom else "nifti_paired"
    return f"dataset_type: {dataset_type}\nsource: {{paired_manifest_path: {out}}}\n"
