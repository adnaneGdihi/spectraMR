"""``BartKspaceDataset`` on the plane: the owner's constructor
over a Rust index and item core, source ``bart_kspace`` (Cartesian, ``datasets/bart.rs``) or
``bart_kspace_radial`` (any other ``sampling``, ``datasets/bart_radial.rs``).

The records are the owner's (``bart_index_record``: ``path``, ``file_id``, the header-only recon
``shape``). Cartesian: Rust reads each ``.cfl``/``.hdr`` pair whole, permutes it into the owner's
canonical role order and serves ``input``/``target`` (the ``ifft2c`` RSS recon), ``kspace`` (re/im
channels) and, under ``b1_from_dam``, ``b1_map``. Radial: one item per ``(file, slice,
repetition)`` (owner ruling 2026-12-08; the owner reads the whole file and fails on those roles),
the indices from the owner's header parse; Rust reads that block and serves ``kspace``, and the
source's heads serve ``input``/``target`` (the golden-angle adjoint and the coil RSS per echo)
and, under ``b0_from_echo``, ``b0_map``. GIL released. Equivalence: ``kspace`` bitwise; the recons,
``b1_map`` and ``b0_map`` allclose (``tests/unit/data/plane/datasets/test_bart.py``,
``test_bart_radial.py``).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.data import BartConfigSchema
from spectramr.data.encodings import read_nifti
from spectramr.data.index.bart_index import bart_index_record
from spectramr.data.io_strategies import BartCflStrategy
from spectramr.data.plane._native import native
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.bart_options import RADIAL_FAMILY, bart_family, bart_options
from spectramr.data.precision import active_precision
from spectramr.data.splits.split_guard import file_records

#: The radial entry meta per selected role (``datasets/bart_radial.rs::SLICE``, ``REPETITION``).
SELECTED = (("slice", "bart_slice"), ("repetition", "bart_repetition"))


def radial_entries(records: list[dict[str, Any]], dim_map: dict[str, int]) -> list[tuple]:
    """One entry per ``(file, slice, repetition)`` of each record, repetition fastest; a role the
    header does not reach has one index (Rust then refuses the rank, as the owner does)."""
    entries: list[tuple] = []
    for r in records:
        base = Path(str(r["path"]))
        hdr = (base.with_suffix("") if base.suffix == ".cfl" else base).with_suffix(".hdr")
        dims = BartCflStrategy._parse_dims(hdr.read_text())
        sizes = [
            (key, dims[dim_map[role]] if dim_map[role] < len(dims) else 1)
            for role, key in SELECTED
            if role in dim_map
        ]
        for at in itertools.product(*(range(n) for _, n in sizes)):
            meta = [(key, i) for (key, _), i in zip(sizes, at, strict=True)]
            entries.append((str(r["path"]), None, str(r["file_id"]), [], meta))
    return entries


class BartKspaceDataset(torch.utils.data.Dataset):
    """BART k-space: ``input``/``target`` recon, ``kspace`` re/im, an optional ``b1_map`` or
    ``b0_map``."""

    _plane_transform_last = True

    def __init__(
        self,
        index: list[str],
        bart_config: BartConfigSchema,
        transform: Callable[[Subject], Subject] | None = None,
    ) -> None:
        if not bart_config.enabled:
            raise ValueError(
                "BartKspaceDataset requires data.bart.enabled=true (and a non-empty bart_dim_map)."
            )
        self.cfg = bart_config
        self.transform = transform
        family = bart_family(bart_config)
        options = bart_options(bart_config, active_precision())
        self.index = [bart_index_record(item, bart_config) for item in index]
        if family == RADIAL_FAMILY:
            entries = radial_entries(self.index, dict(bart_config.bart_dim_map))
        else:
            entries = [(str(r["path"]), None, str(r["file_id"]), [], []) for r in self.index]
        self._entries = entries
        self._core = native.DatasetIndex(family, entries, options)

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
        """Metadata-only shells for the Queue's epoch length, one per item."""
        stub = torch.zeros(1, 1, 1, 1)
        return [
            Subject(input=ScalarImage(tensor=stub), path=path, file_id=file_id)
            for path, _, file_id, _, _ in self._entries
        ]

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject
