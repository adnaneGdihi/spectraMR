"""``M4RawRepetitionTripletDataset`` on the plane: the owner's index
(``data/m4raw/repetition_triplet_index.py``) over a Rust index and item core
(``spectramr_io/.../datasets/m4raw_rep_triplet.rs``).

The index runs once and makes every exclusion, rigid fit and noise fit; Rust serves
each slice with the GIL released: per contrast two repetitions' slices (shifted by the contrast's
offset), the sub-pixel move into the T1 frame (``kernels/shift``), their noise-unit RSS, the
``(3, H, W, 1)`` stacks and ``noise_power``. Equivalence: allclose (FFTs, an RSS root);
``noise_power`` bitwise. Training pairs (``deterministic=False``) are drawn in Rust, keyed on the
active ``draw_scope``'s root and pass and the item index; the owner draws them from Python's
global ``random``, so they are distribution-only equal (uniform over the ordered pairs of distinct
repetitions). Indexing outside a ``draw_scope`` raises when pairs are drawn.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.m4raw.repetition_triplet_index import M4RawRepetitionTripletIndex
from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.datasets.m4raw_triplet import protocol
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.contrastive_views import CONTRASTS
from spectramr.data.plane_spec.family_options import m4raw_repetition_triplet_options
from spectramr.data.precision import active_precision
from spectramr.data.staging.plane_sources import RAW_REPETITION_TRIPLETS

SOURCE = RAW_REPETITION_TRIPLETS


class M4RawRepetitionTripletDataset(torch.utils.data.Dataset):
    """One item per valid slice: ``input`` one repetition per contrast, ``target`` another."""

    def __init__(
        self, t2_root: Path, flair_root: Path, raw_root: Path, split: str, *, deterministic: bool
    ) -> None:
        o = M4RawRepetitionTripletIndex(
            t2_root, flair_root, raw_root, split, deterministic=deterministic
        )
        self.deterministic = deterministic
        self.excluded = o.excluded
        self.records = o.records
        self._protocol = o._protocol
        options = m4raw_repetition_triplet_options(deterministic, active_precision())
        entries = []
        for subject, s in o.records:
            reps = o._reps[subject]
            links = [(c, str(p)) for c, paths in zip(CONTRASTS, reps, strict=True) for p in paths]
            fits = [[dy, dx, offset] for (dy, dx), offset in o._fits[subject]]
            derived = [
                ("fits", np.asarray(fits, np.float64)),
                ("sigma_root", np.asarray([o._sigma2[p] ** 0.5 for r in reps for p in r])),
            ]
            meta = [("subject_id", subject), ("slice_index", int(s)), *protocol(o, subject)]
            entries.append((str(reps[0][0]), int(s), subject, links, meta, derived))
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
