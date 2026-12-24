"""``IsmrmrdKspaceDataset`` on the plane: the owner's constructor
over a Rust index and item core (``spectramr_io/.../datasets/ismrmrd.rs``, source ``ismrmrd``).

One item per ``(file, idx.slice)``: the slices are listed here at construction from the head table
(``native.ismrmrd_slices``, which refuses a slice holding a series). Rust reads each slice through
``core::ismrmrd`` with the owner's ``include`` and serves ``kspace`` (re/im channels),
``trajectory`` and, under ``emit_paired_trajectory``, ``trajectory_measured`` and
``trajectory_nominal``; the recon (``input``/``target``) is the source's heads, the adjoint NUFFT
per coil (``NufftAdjointRecon``) then the coil RSS (``CoilCombineTransform``), GIL released. The
nominal sibling is resolved here, at construction, by the owner's ``resolve_nominal_file``.

Declared value changes (owner ruling 2026-12-09): the owner serves one item per file, summing its
slices into one adjoint; ``iterative`` is Pipe-Menon here, not the retired dense solver;
kx and ky follow the header's ``kBasisType`` (columns 1 and 2 of a field-camera td-13 file, where
the owner reads 0 and 1); ``im_size``/``trajectory_scale`` ``'reconspace'`` exist here only.
Equivalence on a one-slice file: ``kspace`` and the trajectories bitwise; ``input``/``target``
allclose for ``density_compensation`` ``none``/``radial`` (the NUFFT).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.data import IsmrmrdConfigSchema
from spectramr.data.encodings import read_nifti
from spectramr.data.index.file_lookup import resolve_nominal_file
from spectramr.data.plane._native import native
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.ismrmrd_options import FAMILY, enabled, ismrmrd_options
from spectramr.data.precision import active_precision
from spectramr.data.splits.split_guard import file_records

#: The link role of a measured file's nominal sibling (``datasets/ismrmrd.rs::NOMINAL``).
NOMINAL = "trajectory_nominal"


class IsmrmrdKspaceDataset(torch.utils.data.Dataset):
    """ISMRMRD raw acquisitions: ``input``/``target`` recon, ``kspace`` re/im, the trajectories."""

    _plane_transform_last = True

    def __init__(
        self,
        index: list[str],
        ismrmrd_config: IsmrmrdConfigSchema,
        transform: Callable[[Subject], Subject] | None = None,
    ) -> None:
        self.cfg = enabled(ismrmrd_config)
        self.index = list(index)
        self.transform = transform
        glob = self.cfg.nominal_file_glob if self.cfg.emit_paired_trajectory else None
        include = [str(c) for c in self.cfg.include]
        entries = []
        for p in self.index:
            links = [] if glob is None else [(NOMINAL, resolve_nominal_file(p, glob))]
            for k in native.ismrmrd_slices(str(p), include=include):
                entries.append((str(p), int(k), Path(p).stem, links, []))
        self._core = native.DatasetIndex(
            FAMILY, entries, ismrmrd_options(self.cfg, active_precision())
        )

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict[str, Any]]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return file_records(self.index)

    def __len__(self) -> int:
        return len(self._core)

    def dry_iter(self) -> list[Subject]:
        """Cheap shells for the Queue's epoch length, as the owner's (no voxel read)."""
        stub = torch.zeros(1, 1, 1, 1)
        return [Subject(input=ScalarImage(tensor=stub)) for _ in range(len(self))]

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject
