"""The one writer of synthesised (degraded, clean) volume pairs and their manifest v1."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from spectramr.data.index.manifest_v1 import write_v1
from spectramr.data.nifti_export import (
    VoxelGeometry,
    verify_slice_last_nifti,
    write_slice_last_nifti,
)

__all__ = ["SyntheticPair", "write_synthetic_pairs"]


@dataclass(frozen=True)
class SyntheticPair:
    """A degraded volume and its clean source ``[S, H, W]`` on one grid, and who they belong to."""

    stem: str
    subject_id: str
    degraded: torch.Tensor
    clean: torch.Tensor
    spacing_mm: tuple[float, float, float]
    contrast: str
    target_contrast: str
    split: str
    source: str
    #: Tesla of ``degraded`` (the model's input), for arms that read ``expose.field_strength``.
    field_strength: float | None = None


def write_synthetic_pairs(pairs: Iterable[SyntheticPair], out: Path, manifest_name: str) -> Path:
    """Write every pair under ``out/lq`` and ``out/hq`` and return the manifest naming them.

    Writes are slice-LAST, the layout the paired-NIfTI loader slices, and are read back: a
    transposed write would hand the downstream arm a cut through the wrong plane.
    """
    records: list[dict[str, Any]] = []
    for pair in pairs:
        geometry = VoxelGeometry(
            slice_mm=float(pair.spacing_mm[0]),
            row_mm=float(pair.spacing_mm[1]),
            col_mm=float(pair.spacing_mm[2]),
            n_slices=int(pair.clean.shape[0]),
            rows=int(pair.clean.shape[1]),
            cols=int(pair.clean.shape[2]),
            slice_gap_assumed_zero=True,
            source=pair.source,
        )
        written = []
        for side, volume in (("lq", pair.degraded), ("hq", pair.clean)):
            path = write_slice_last_nifti(out / side / f"{pair.stem}.nii.gz", volume, geometry)
            verify_slice_last_nifti(path, volume, geometry.zooms())
            written.append(path.relative_to(out).as_posix())
        field = {} if pair.field_strength is None else {"field_strength": pair.field_strength}
        records.append(
            {
                "path": written[0],
                "subject_id": pair.subject_id,
                "contrast": pair.contrast,
                "target_path": written[1],
                "target_contrast": pair.target_contrast,
                "pairing_status": "paired",
                "split_hint": pair.split,
                **field,
            }
        )
    if not records:
        raise ValueError("cannot write a manifest of zero pairs")
    return write_v1("manifest_from_pairs", out, "flat_nifti", records, out / manifest_name)
