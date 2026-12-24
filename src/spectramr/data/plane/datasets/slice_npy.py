"""``SliceDataset`` on the plane: the owner's constructor over
a Rust index and item core (``spectramr_io/.../datasets/slice_npy.rs``).

Python resolves each file's stamps once, at construction, through the owner's name parse; Rust
reads the ``(2, H, W)`` ``.npy`` file, checks its shape with the owner's text and serves channel 0
as ``input`` and channel 1 as ``target`` ``(1, H, W, 1)`` in the plan's float, GIL released.
A file the owner reads through another ``load_tensor_from_file`` format raises
``NotImplementedError`` at construction, naming the format. Equivalence: bitwise.
"""

from __future__ import annotations

import glob
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.index.contrasts import CONTRAST_TO_IDX, extract_contrast_from_filename
from spectramr.data.plane._native import native
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.precision import active_precision, precision_options
from spectramr.data.splits.split_guard import file_records

FAMILY = "slice_npy"
logger = logging.getLogger(__name__)


def _suffix(path: str) -> str:
    """``load_tensor_from_file``'s dispatch suffix."""
    p = Path(path)
    suffix = p.suffix.lower()
    return ".nii.gz" if suffix == ".gz" and p.stem.lower().endswith(".nii") else suffix


def _stamps(filepath: str) -> list[tuple[str, Any]]:
    """The owner's per-item name parse, in its key order."""
    filename = Path(filepath).stem
    contrast = extract_contrast_from_filename(filename)
    parts = filename.split("_")
    slice_num = -1
    for p in parts:
        if p.startswith("slice"):
            try:
                slice_num = int(p[5:])
            except ValueError as exc:
                logger.debug("Suppressed exception: %s", exc)
    return [
        ("contrast", contrast),
        ("contrast_idx", CONTRAST_TO_IDX.get(contrast, CONTRAST_TO_IDX["unknown"])),
        ("subject_id", parts[0] if parts else "unknown"),
        ("slice_num", slice_num),
        ("file_id", filename),
    ]


class SliceDataset(torch.utils.data.Dataset):
    """One item per ``(2, H, W)`` ``.npy`` file: ULF ``input``, HF ``target``."""

    _plane_transform_last = True

    ULF_FIELD_STRENGTH = 0.064
    HF_FIELD_STRENGTH = 3.0

    def __init__(
        self,
        data_dir: str | None = None,
        transform: Any | None = None,
        file_list: list[str] | None = None,
    ):
        self.data_dir = Path(data_dir) if data_dir is not None else Path(".")
        self.transform = transform
        if file_list is not None:
            self.files = list(file_list)
        else:
            if data_dir is None:
                raise ValueError("Either data_dir or file_list must be provided.")
            self.files = sorted(glob.glob(f"{data_dir}/*.npy"))
        if len(self.files) == 0:
            raise RuntimeError(
                "No .npy files found. "
                "Expected files with shape [2, H, W] and naming: "
                "sub-{id}_{contrast}_slice{num}.npy"
            )
        formats = [s for s in map(_suffix, map(str, self.files)) if s != ".npy"]
        native.DatasetIndex.refuse(FAMILY, [("file_format", formats[0])] if formats else [])
        entries = []
        for f in map(str, self.files):
            meta = _stamps(f)
            entries.append((f, None, str(meta[2][1]), [], meta))
        counts = Counter(m[0][1] for *_, m in entries)
        logger.info(
            f"[SliceDataset] Found {len(self.files)} slices\n"
            f"  Contrast distribution: {dict(counts)}"
        )
        self._core = native.DatasetIndex(FAMILY, entries, precision_options(active_precision()))

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict[str, Any]]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return file_records(self.files)

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        if self.transform is not None:
            try:
                subject = call_fresh(self.transform, subject)
            except Exception as e:
                filename = Path(str(self.files[idx])).stem
                raise RuntimeError(
                    f"[SliceDataset] Transform failed for {filename!r}: {e}. "
                    "Refusing to return untransformed data."
                ) from e
        return subject
