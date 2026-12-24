"""``ContrastAwarePairedDataset`` on the plane: the owner's constructor over a Rust index and item core
(``spectramr_io/.../datasets/nifti_volume.rs``, kind ``volume``, ``layout="contrast"``, row 2's
``NiftiImages``).

The shell keeps the owner's refusals (``bidirectional_mode``, a target-less record of a paired
split, the retry limit), resolves the swap, the contrast stamps and the field-strength pair once per
record at construction (a record missing its field raises there, not at the item), and runs the
owner's NaN skip: Rust reads ``input`` and ``target`` whole through ``NiftiStrategy``'s layout and
held dtype (identity affines, the owner passes none), serves the stamps in the owner's order and,
under ``skip_nan_samples``, notes a NaN in the input or else the target, on which the shell moves
to the next record as the owner does. A non-``nifti`` ``io_strategy`` and a file that is not
``.nii``/``.nii.gz`` raise ``NotImplementedError`` by name at construction. The options come from
``contrast_aware_options``, which ``build_plane_spec`` calls too. ``verify_contrast`` logs the
owner's keyword warnings once per file at construction (the owner logs them per item). Equivalence: bitwise.
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.data.batch_types import TargetlessSampleError
from spectramr.data.encodings import read_nifti
from spectramr.data.index.contrast_records import (
    ContrastConfig,
    detect_contrast,
    refuse_bidirectional_mode,
)
from spectramr.data.index.field_strength_pair import _field
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._source import dataset_index, refuse
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.dataset_options import contrast_aware_options
from spectramr.data.precision import active_precision
from spectramr.data.staging.plane_sources import PLANE_SOURCES

logger = logging.getLogger(__name__)
SOURCE = PLANE_SOURCES["contrast_aware_paired"]
_SUFFIXES = (".nii", ".nii.gz")


def _strengths(record: dict, swap: bool) -> list[tuple[str, np.ndarray]]:
    source, target = _field(record, "input_field"), _field(record, "target_field")
    if swap:
        source, target = target, source
    return [
        ("field_strength_source_t", np.array([source], np.float32)),
        ("field_strength_t", np.array([target], np.float32)),
    ]


class ContrastAwarePairedDataset(torch.utils.data.Dataset):
    """Paired NIfTI of an input and a target contrast, unnormalized."""

    _plane_transform_last = True

    def __init__(
        self,
        index: list[dict],
        input_contrast: ContrastConfig,
        target_contrast: ContrastConfig,
        io_strategy: str = "nifti",
        transform: Any = None,
        verify_contrast: bool = True,
        skip_nan_samples: bool = True,
        max_skip_attempts: int = 10,
        bidirectional_mode: str = "ulf_to_hf",
        allow_unpaired: bool = False,
        expose_field_strength_pair: bool = False,
    ):
        self.index = index
        self.transform = transform
        self.input_contrast = input_contrast
        self.target_contrast = target_contrast
        self.io_strategy = io_strategy
        self.verify_contrast = verify_contrast
        self.skip_nan_samples = skip_nan_samples
        self.max_skip_attempts = max_skip_attempts
        self.bidirectional_mode = bidirectional_mode
        self.allow_unpaired = allow_unpaired
        refuse_bidirectional_mode(bidirectional_mode)
        self._swap = bidirectional_mode == "hf_to_ulf"
        self.expose_field_strength_pair = expose_field_strength_pair
        self._skipped_indices: set[int] = set()
        self._skip_count = 0
        refused = []
        if io_strategy not in ("nifti", "paired_nifti"):
            refused.append(("io_strategy", io_strategy))
        keys = ("target_path", "primary_path") if self._swap else ("primary_path", "target_path")
        paths = [str(r[k]) for r in index for k in keys if r.get(k)]
        odd = [p for p in paths if not p.endswith(_SUFFIXES)]
        if odd:
            refused.append(("file_format", Path(odd[0]).suffix))
        refuse(SOURCE, refused[:1])
        contrasts = (
            (target_contrast, input_contrast) if self._swap else (input_contrast, target_contrast)
        )
        if verify_contrast:
            self._warn_contrast(index, keys, contrasts)
        entries = [self._entry(r, keys, contrasts) for r in index]
        options = contrast_aware_options(
            skip_nan_samples=skip_nan_samples, precision=active_precision()
        )
        self._core = dataset_index(SOURCE, entries, options)

    def _warn_contrast(self, index: list[dict], keys: tuple[str, str], contrasts) -> None:
        """The owner's keyword warnings for each file, logged here at construction."""
        for r in index:
            for role, key, c in zip(("Input", "Target"), keys, contrasts, strict=True):
                path = r.get(key)
                if path and not detect_contrast(str(path), c):
                    logger.warning(
                        f"{role} file {Path(path).name} does not match expected contrast "
                        f"{c.name} (keywords: {c.keywords})"
                    )

    def _entry(self, record: dict, keys: tuple[str, str], contrasts) -> tuple:
        input_path = record[keys[0]]
        meta: list[tuple[str, Any]] = [
            ("input_contrast", contrasts[0].name),
            ("input_path", str(input_path)),
            ("file_id", record.get("file_id", Path(input_path).stem)),
        ]
        links = []
        target = record.get(keys[1])
        if target:
            links.append(("target", str(target)))
            meta += [("target_contrast", contrasts[1].name), ("target_path", str(target))]
        meta.append(("has_target", bool(target)))
        if self.expose_field_strength_pair:
            meta += _strengths(record, self._swap)
        return (str(input_path), None, str(record.get("subject_id", "")), links, meta)

    @classmethod
    def refuse_unbuilt(cls, **kwargs: Any) -> None:
        """Raise what building this split would raise; nothing is read or built."""
        bound = inspect.signature(cls.__init__).bind(None, **kwargs)
        bound.apply_defaults()
        refuse_bidirectional_mode(bound.arguments["bidirectional_mode"])

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int, _attempt: int = 0) -> Subject:
        while True:
            if _attempt >= self.max_skip_attempts:
                raise RuntimeError(
                    f"Failed to load valid sample after {self.max_skip_attempts} attempts. "
                    f"Dataset may have too many corrupted files. "
                    f"Find the files containing NaN and remove them."
                )
            record = self.index[idx]
            if not self.allow_unpaired and not record.get("target_path"):
                raise TargetlessSampleError(
                    f"ContrastAwarePairedDataset record {record.get('file_id', idx)!r} has no "
                    "target_path but this split is paired (allow_unpaired=False): the index "
                    "builder admitted an unpaired record into it."
                )
            notes: list[str] = []
            subject = self._core.get(idx, ScalarImage, Subject, read_nifti, notes.extend)
            if not notes:
                break
            logger.warning(f"[SKIP] Sample {idx} {notes[0]}. Trying next sample...")
            self._skipped_indices.add(idx)
            self._skip_count += 1
            if self._skip_count % 10 == 0:
                logger.error(
                    f"[NaN WARNING] Skipped {self._skip_count} samples with NaN so far. "
                    "This indicates dataset corruption; find the files containing NaN."
                )
            idx, _attempt = (idx + 1) % len(self), _attempt + 1
        if self.transform:
            subject = call_fresh(self.transform, subject)
        return subject

    def dry_iter(self) -> list[Subject]:
        """Metadata-only shells for the Queue's epoch length, as the owner's."""
        stub = torch.zeros(1, 1, 1, 1)
        out = []
        for record in self.index:
            path = str(record.get("primary_path", record.get("path", "unknown")))
            file_id = record.get("file_id", Path(path).stem)
            out.append(Subject(input=ScalarImage(tensor=stub), path=path, file_id=file_id))
        return out
