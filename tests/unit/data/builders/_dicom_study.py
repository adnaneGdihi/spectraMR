"""A made-up DICOM study on disk: one folder per subject, written without the reader under test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import spectramr_io as sio
from spectramr_io.testing import dicom

#: What the headers say of the patient; none of it may leave the files.
PERSON = {
    "PatientName": "DOE^JANE", "PatientID": "MRN48151623", "PatientBirthDate": "19610412",
    "AccessionNumber": "ACC777001", "StudyDescription": "KNEE PAIN FOLLOWUP",
    "SeriesDescription": "HOUSE GREGORY T1", "StudyDate": "20210305",
}  # fmt: skip
ROWS, COLUMNS, SLICES = 8, 10, 4


def series(folder: Path, seed: int, *, shape=(ROWS, COLUMNS), slices=SLICES, **elements) -> Path:
    folder.parent.mkdir(parents=True, exist_ok=True)
    return dicom.write_series(folder, n=slices, shape=shape, seed=seed, **{**PERSON, **elements})


def into(folder: Path, other: Path) -> Path:
    """The files of ``other`` moved into ``folder``."""
    for f in sorted(other.iterdir()):
        f.rename(folder / f"{other.name}_{f.name}")
    other.rmdir()
    return folder


def two_echoes(folder: Path, seed: int, **kw) -> Path:
    """One folder that holds two volumes, ``echo1`` and ``echo2``."""
    first = series(folder, seed, EchoTime=10.0, **kw)
    return into(first, series(folder.with_name("late"), seed + 100, EchoTime=20.0, **kw))


def study(root: Path, subjects: int = 4, **kw) -> Path:
    """``root/<subject>/T1``, each folder with two echoes."""
    for n in range(subjects):
        two_echoes(root / f"sub{n}" / "T1", n, **kw)
    return root


def paired_manifest(root: Path, out: Path, subjects: int = 4) -> Path:
    """The late echo of each folder as the input and the early one of the same folder as the target."""
    rows = [
        {
            "path": f"sub{n}/T1", "volume": "echo2", "subject_id": f"sub{n}", "contrast": "T1w",
            "target_path": f"sub{n}/T1", "target_volume": "echo1", "target_contrast": "T1w",
            "pairing_status": "paired",
        }
        for n in range(subjects)
    ]  # fmt: skip
    sio.manifest_from_pairs(str(root), "dicom_folders", rows, out=str(out))
    return out


def stored(folder: Path, echo_time: float) -> np.ndarray:
    """``(x, y, z)`` of the volume of ``echo_time``, read by pydicom slice by slice."""
    import pydicom

    slices = [pydicom.dcmread(f) for f in folder.iterdir()]
    kept = sorted(
        (s for s in slices if float(s.EchoTime) == echo_time),
        key=lambda s: float(s.ImagePositionPatient[2]),
    )
    return np.stack([s.pixel_array for s in kept], -1).transpose(1, 0, 2).astype(np.float32)
