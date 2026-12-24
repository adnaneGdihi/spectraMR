"""Index records backed by small real NIfTI files, for datasets that read in Rust."""

from __future__ import annotations

import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np


def on_disk(index: list[dict]) -> list[dict]:
    """``index`` with every ``primary_path`` replaced by a written file of the same name."""
    root = Path(tempfile.mkdtemp())
    out = []
    for record in index:
        path = root / Path(record["primary_path"]).name
        image = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
        nib.save(nib.Nifti1Image(image, np.eye(4)), path)
        out.append({**record, "primary_path": str(path)})
    return out
