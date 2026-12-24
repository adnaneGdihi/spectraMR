"""The ``synthetic`` route on the plane: ``DatasetInstantiator._create_synthetic_dataset``'s
subjects over a Rust generator (``spectramr_io/.../datasets/synthetic.rs``, family ``synthetic``).

One split holds the owner's draw indices (``plane_spec.synthetic_options.synthetic_split``). Item
``j`` serves ``input = 0.5 z + 0.5``, ``target = input + 0.1 z'`` ``(1, H, W, D)`` in the plan's
float, ``mri`` a second image over the target's tensor, ``physics`` float32 ``(1, 4)`` uniforms
and ``file_id`` ``synthetic_{j:04d}``: the owner's keys, order, shapes and dtypes. The owner draws
once from torch's global generator; here draw ``j`` comes from a Philox stream keyed on the
active draw scope's root and ``j``, so an item is fixed for the run, as the owner's, and the
values equal the owner's in distribution only. Reading an item outside a draw scope raises.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from spectramr.data.encodings import read_nifti
from spectramr.data.index.recorded_subjects import synthetic_records
from spectramr.data.plane._native import native
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._generated_meta import GeneratedMeta
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.synthetic_options import synthetic_options
from spectramr.data.precision import active_precision

FAMILY = "synthetic"


class SyntheticDataset(GeneratedMeta, torch.utils.data.Dataset):
    """The smoke-test subjects of the draw indices ``draws`` with ``patch`` ``(H, W, D)``."""

    _plane_transform_last = True

    def __init__(
        self,
        draws: Sequence[int],
        patch: tuple[int, int, int],
        transform: Callable[[Subject], Subject] | None = None,
    ) -> None:
        self.draws = [int(j) for j in draws]
        self.transform = transform
        entries = [
            ("", j, f"synthetic_{j:04d}", [], [("file_id", f"synthetic_{j:04d}")])
            for j in self.draws
        ]
        options = synthetic_options(patch, active_precision())
        self._core = native.DatasetIndex(FAMILY, entries, options)
        self._set_generated_meta([e[2] for e in entries], patch)

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict[str, Any]]:
        """The owner's records: the draw index is the seed (SPEC-LIFECYCLE-001 I10)."""
        return synthetic_records(self.draws, "synthetic")

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject


__all__ = ["SyntheticDataset"]
