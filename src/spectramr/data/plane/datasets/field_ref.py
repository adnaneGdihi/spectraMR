"""``FieldRefDataset`` on the plane: the owner's constructor
over a Rust index and item core (``spectramr_io/.../datasets/nifti_volume.rs``, kind ``volume``,
``layout="images"``).

The records come from the owner's ``build_field_ref_index``. Rust reads each record's anatomy
(``input``, and a copy as ``target``) and its shared ``b0_map``/``b1_map`` whole through
``NiftiStrategy``'s layout and held dtype, each with the identity affine (the owner passes none),
GIL released. A file that is not ``.nii``/``.nii.gz`` raises ``NotImplementedError`` at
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

SOURCE = PLANE_SOURCES["field_ref"]
_SUFFIXES = (".nii", ".nii.gz")
_MAPS = ("b0_map", "b1_map")


class FieldRefDataset(torch.utils.data.Dataset):
    """Anatomy NIfTI: ``input``/``target`` = anatomy, plus the real ``b0_map``/``b1_map``."""

    _plane_transform_last = True

    def __init__(
        self,
        index: list[dict[str, str | None]],
        transform: Callable[[Subject], Subject] | None = None,
    ) -> None:
        self.index = list(index)
        self.transform = transform
        paths = [str(r[k]) for r in self.index for k in ("target", *_MAPS) if r.get(k)]
        odd = [p for p in paths if not p.endswith(_SUFFIXES)]
        refuse(SOURCE, [("file_format", Path(odd[0]).suffix)] if odd else [])
        entries = [
            (
                str(r["target"]),
                None,
                Path(str(r["target"])).name,
                [(k, str(r[k])) for k in _MAPS if r.get(k)],
                [],
            )
            for r in self.index
        ]
        self._core = dataset_index(SOURCE, entries, precision_options(active_precision()))

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict[str, Any]]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return file_records(self.index, "target")

    def __len__(self) -> int:
        return len(self._core)

    def dry_iter(self) -> list[Subject]:
        """Metadata-only shells for the Queue's epoch length, as the owner's."""
        stub = torch.zeros(1, 1, 1, 1)
        return [Subject(input=ScalarImage(tensor=stub)) for _ in range(len(self))]

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject
