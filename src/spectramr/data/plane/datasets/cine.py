"""``CineMRIDataset`` on the plane: the owner's constructor
over a Rust index and item core (``spectramr_io/.../datasets/cine.rs``, kind ``volume``,
``layout="frames"``).

The shell keeps the owner's ``enabled`` refusal and resolves each record's ``subject_id`` and
``file_id`` defaults once at construction; the options come from ``cine_options``, the derivation
``build_plane_spec`` calls too. Rust reads each volume as ``_load_4d_volume`` does (NIfTI held as
``float_dtype(stored)``, ``.npy`` through ``load_tensor_from_file`` then ``as_float``, a top-level
``.pt`` tensor then ``as_float``), checks the rank and ``total_frames`` with the owner's texts, moves
the frame axis to the channel slot and serves ``input``, ``frame_order``, ``n_frames``,
``subject_id``, ``file_id`` and ``target`` (the sibling, read the same way, or a copy of the
input), identity affines, GIL released. Equivalence: bitwise.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.data import TemporalConfigSchema
from spectramr.data.encodings import read_nifti
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.dataset_options import cine_options
from spectramr.data.precision import active_precision
from spectramr.data.splits.split_guard import file_records
from spectramr.data.staging.plane_sources import PLANE_SOURCES

SOURCE = PLANE_SOURCES["cine"]


class CineMRIDataset(torch.utils.data.Dataset):
    """Yields plane Subjects for 4D cine reconstruction, frames in the channel slot."""

    _plane_transform_last = True

    def __init__(
        self,
        index: list[dict[str, Any]],
        temporal_config: TemporalConfigSchema,
        transform: Callable | None = None,
    ):
        if not temporal_config.enabled:
            raise ValueError("CineMRIDataset requires temporal_config.enabled=True.")
        self.index = index
        self.config = temporal_config
        self.transform = transform
        sibling = temporal_config.target_source == "sibling"
        entries = []
        for idx, record in enumerate(index):
            path = Path(record["path"])
            target = record.get("target_path")
            links = [("target", str(target))] if sibling and target is not None else []
            meta = [
                ("subject_id", record.get("subject_id", f"cine-{idx:06d}")),
                ("file_id", record.get("file_id", path.stem)),
            ]
            entries.append((str(path), None, str(meta[0][1]), links, meta))
        options = cine_options(temporal_config, precision=active_precision())
        self._core = dataset_index(SOURCE, entries, options)

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict[str, Any]]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return file_records(self.index)

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject

    def dry_iter(self) -> list[Subject]:
        """Subject shells for the Queue's epoch length, as the owner's (no voxels loaded)."""
        stub = torch.zeros(1, 1, 1, 1)
        return [
            Subject(
                input=ScalarImage(tensor=stub),
                target=ScalarImage(tensor=stub),
                frame_order=[0],
                n_frames=1,
                subject_id=record.get("subject_id", "unknown"),
                file_id=record.get("file_id", "unknown"),
            )
            for record in self.index
        ]
