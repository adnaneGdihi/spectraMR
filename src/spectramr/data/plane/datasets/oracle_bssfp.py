"""``OracleBssfpDataset`` on the plane: the owner's constructor
over a Rust index and item core (``spectramr_io/.../datasets/nifti_shapes.rs``, kind ``volume``,
``layout="bssfp"``, row 2's ``NiftiImages``).

The records come from the owner's ``build_oracle_bssfp_index``. Rust reads each record's stack and
its shared ``b0_map`` whole through ``NiftiStrategy``'s read, squeezes them as the owner does and
serves ``input`` (the stack ``(2N, H, W, 1)``), ``target`` (a copy) and ``b0_map`` ``(1, H, W, 1)``,
identity affines, GIL released. A stack that is not ``[H, W, 2N]`` raises the owner's
``ValueError``; a file that is not ``.nii``/``.nii.gz`` raises ``NotImplementedError`` at
construction, naming its suffix. Equivalence: bitwise.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._source import dataset_index, refuse
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.precision import active_precision, precision_options
from spectramr.data.splits.split_guard import file_records
from spectramr.data.staging.plane_sources import PLANE_SOURCES

SOURCE = PLANE_SOURCES["oracle_bssfp"]
_SUFFIXES = (".nii", ".nii.gz")
_MAPS = ("b0_map",)


class OracleBssfpDataset(torch.utils.data.Dataset):
    """Phase-cycled bSSFP stack: ``input``/``target`` = stack, plus the real ``b0_map``."""

    _plane_transform_last = True

    def __init__(
        self,
        index: list[dict[str, str | None]],
        transform: Callable[[Subject], Subject] | None = None,
    ) -> None:
        self.index = list(index)
        self.transform = transform
        paths = [str(r[k]) for r in self.index for k in ("stack", *_MAPS) if r.get(k)]
        odd = [p for p in paths if not p.endswith(_SUFFIXES)]
        refuse(SOURCE, [("file_format", Path(odd[0]).suffix)] if odd else [])
        entries = [
            (str(r["stack"]), None, Path(str(r["stack"])).name, [("b0_map", str(r["b0_map"]))], [])
            for r in self.index
        ]
        self._core = dataset_index(SOURCE, entries, precision_options(active_precision()))

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict[str, Any]]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return file_records(self.index, "stack")

    def __len__(self) -> int:
        return len(self._core)

    def dry_iter(self) -> list[Subject]:
        """Metadata-only shells for the Queue's epoch length, as the owner's."""
        stub = torch.zeros(1, 1, 1, 1)
        return [
            Subject(
                input=ScalarImage(tensor=stub),
                stack=str(r.get("stack", "unknown")),
                file_id=Path(str(r.get("stack", "unknown"))).stem,
            )
            for r in self.index
        ]

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject
