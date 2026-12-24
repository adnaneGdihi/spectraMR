"""``PngPairedDataset`` on the plane: the owner's constructor
over a Rust index and item core (``spectramr_io/.../datasets/png_pair.rs``).

The records come from the owner's ``build_png_paired_index``. Rust decodes each PNG to Pillow's
``convert("L")`` luma and serves ``input`` (LR), ``target`` (HR) and, when the record names one,
``lesion`` (a ``LabelMap`` of the same float values, as the owner's) as ``(1, H, W, 1)`` luma / 255
in the plan's float, then ``stem``, GIL released. Equivalence: bitwise.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.image import LabelMap, ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.precision import active_precision, precision_options
from spectramr.data.splits.split_guard import file_records
from spectramr.data.staging.plane_sources import PLANE_SOURCES

SOURCE = PLANE_SOURCES["png_paired"]


class PngPairedDataset(torch.utils.data.Dataset):
    """LR/HR PNG pairs: ``input`` = LR, ``target`` = HR, an optional ``lesion``."""

    _plane_transform_last = True

    def __init__(
        self,
        index: list[dict[str, str | None]],
        transform: Callable[[Subject], Subject] | None = None,
    ) -> None:
        self.index = list(index)
        self.transform = transform
        entries = []
        for rec in self.index:
            links = [("target", str(rec["target"]))]
            if rec.get("lesion"):
                links.append(("lesion", str(rec["lesion"])))
            entries.append(
                (str(rec["input"]), None, str(rec["stem"]), links, [("stem", rec["stem"])])
            )
        self._core = dataset_index(SOURCE, entries, precision_options(active_precision()))

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return file_records(self.index)

    def __len__(self) -> int:
        return len(self._core)

    def dry_iter(self) -> list[Subject]:
        """Metadata-only shells for the Queue's epoch length, as the owner's."""
        stub = torch.zeros(1, 1, 1, 1)
        return [Subject(input=ScalarImage(tensor=stub)) for _ in range(len(self))]

    def __getitem__(self, idx: int) -> Any:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti, None, LabelMap)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject
