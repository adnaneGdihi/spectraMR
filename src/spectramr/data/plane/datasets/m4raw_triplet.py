"""``M4RawTripletDataset`` on the plane: the owner's index (``data/m4raw/triplet_index.py``) over a
Rust index and item core (``spectramr_io/.../datasets/m4raw_triplet.rs``).

The index runs once and makes every refusal, exclusion and noise fit; Rust serves
each slice with the GIL released: the three series' k-space slices, their noise-unit coil RSS and
the ``(3, H, W, 1)`` stack. Equivalence: allclose (an FFT and an RSS root). Training views are drawn
in Rust, keyed on the active ``draw_scope``'s root and pass and the item index; the owner draws
them from torch's global generator, so they are distribution-only equal (uniform over the six
ordered pairs). Indexing outside a ``draw_scope`` raises when views are drawn.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.m4raw.triplet_index import M4RawTripletIndex
from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.contrastive_views import ContrastiveViews
from spectramr.data.plane_spec.family_options import m4raw_triplet_options
from spectramr.data.precision import active_precision
from spectramr.data.staging.plane_sources import PLANE_SOURCES

SOURCE = PLANE_SOURCES["m4raw_triplet"]


def protocol(o: M4RawTripletIndex, subject: str) -> list[tuple[str, object]]:
    """The subject's protocol tensors as entry stamps (int64 lists, float32 arrays)."""
    out: list[tuple[str, object]] = []
    for key, value in o._protocol[subject].items():
        ints = not value.is_floating_point()
        out.append((key, [int(v) for v in value] if ints else value.numpy()))
    return out


class M4RawTripletDataset(torch.utils.data.Dataset):
    """One item per valid slice of each registered subject: ``input``/``target`` (3, H, W, 1)."""

    def __init__(
        self,
        t2_root: Path,
        flair_root: Path,
        split: str,
        views: ContrastiveViews | None = None,
    ) -> None:
        o = M4RawTripletIndex(t2_root, flair_root, split, views)
        self.views = views
        self.records = o.records
        self.excluded = o.excluded
        self._protocol = o._protocol
        self._files = o._files
        options = m4raw_triplet_options(views, active_precision())
        entries = []
        for subject, s in o.records:
            paths = o._files[subject]
            meta = [("subject_id", subject), ("slice_index", int(s)), *protocol(o, subject)]
            if views is not None:
                meta.append(("subject_index", int(o._subject_index[subject])))
            derived = [
                ("sigma_root", np.asarray([o._sigma2[p] ** 0.5 for p in paths], np.float64)),
                ("nex_root", np.asarray([o._nex[p] ** 0.5 for p in paths], np.float64)),
            ]
            links = [("series", str(p)) for p in paths]
            entries.append((str(paths[0]), int(s), subject, links, meta, derived))
        self._core = dataset_index(SOURCE, entries, options)

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return [{"subject_id": s, "file_id": s, "slice": i} for s, i in self.records]

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, i: int) -> Subject:
        if i < 0:
            i += len(self)
        return self._core.get(i, ScalarImage, Subject, read_nifti)
