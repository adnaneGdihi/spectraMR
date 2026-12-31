"""``FMRIBoldSeriesDataset`` on the plane: the owner's constructor over a Rust index and item core
(``spectramr_io/.../datasets/nifti_shapes.rs``, kind ``volume``, ``layout="series"``, row 2's
``NiftiImages``).

The shell keeps the owner's ``target_source`` refusal and finds each volume's sibling target with
the owner's ``_sibling_target``, once at construction (a missing sibling raises the owner's
``FileNotFoundError`` at the item, as the owner does). Rust reads both series as ``_read_volume``
does (a NIfTI file ``.to(float32)``, an ``.npy`` file as stored), checks they are 4-D with the
owner's texts, holds them ``as_float`` and serves ``input`` and ``target`` ``(T, H, W, D)``, then
``frame_order``, ``num_frames``, ``tr``, ``phase_encode_axis`` (Python values) and ``source_path``,
GIL released. A volume of another format raises ``NotImplementedError`` by name at the item (the
owner reads it through nibabel's float64 ``get_fdata``). Equivalence: bitwise, but for the affines:
a NIfTI volume carries its header's, which the steps in millimetres need, where the owner served
the identity (an ``.npy`` still does).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from spectramr.data.encodings import read_nifti, read_nifti_geometry
from spectramr.data.index.file_lookup import _sibling_target
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._source import dataset_index, refuse
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.precision import active_precision, precision_options
from spectramr.data.splits.split_guard import file_records
from spectramr.data.staging.plane_sources import PLANE_SOURCES

SOURCE = PLANE_SOURCES["fmri"]
_FORMATS = (".nii", ".nii.gz", ".npy")


class FMRIBoldSeriesDataset(torch.utils.data.Dataset):
    """4-D BOLD series and its sibling target, with the time axis kept legible."""

    _plane_transform_last = True

    def __init__(
        self,
        index: list[dict[str, str]],
        transform: Callable[[Any], Any] | None = None,
        *,
        tr_seconds: float = 0.72,
        phase_encode_axis: int = -2,
        target_source: str | None = None,
        target_suffix: str = "_target",
    ) -> None:
        self.index = list(index)
        self.transform = transform
        self.tr_seconds = float(tr_seconds)
        self.phase_encode_axis = int(phase_encode_axis)
        if target_source != "sibling":
            raise ValueError(
                "FMRIBoldSeriesDataset requires data.fmri.target_source: sibling "
                "-- a paired acquisition (blip-up/blip-down is the standard fMRI "
                f"answer), matched by data.fmri.target_suffix. Got "
                f"{target_source!r}. There is no self-pairing option: with "
                "target == input both fMRI strategies have a trivial minimum and "
                "would train to a worthless answer while every metric improved."
            )
        self.target_source = target_source
        self.target_suffix = str(target_suffix)
        odd = [r["volume"] for r in self.index if not str(r["volume"]).lower().endswith(_FORMATS)]
        refuse(SOURCE, [("file_format", Path(odd[0]).suffix)] if odd else [])
        entries = []
        self._no_target: dict[int, Path] = {}
        self._pairs: list[tuple[str, str]] = []
        self._affines: dict[str, Any] = {}
        for i, r in enumerate(self.index):
            path = Path(r["volume"])
            target = _sibling_target(path, self.target_suffix)
            if target is None:
                self._no_target[i] = path
                target = path  # never read: __getitem__ raises the owner's error first
            meta = [
                ("tr", self.tr_seconds),
                ("phase_encode_axis", self.phase_encode_axis),
                ("source_path", str(path)),
            ]
            self._pairs.append((str(path), str(target)))
            entries.append((str(path), None, path.name, [("target", str(target))], meta))
        self._core = dataset_index(SOURCE, entries, precision_options(active_precision()))

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def split_records(self) -> list[dict[str, Any]]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return file_records(self.index, "volume")

    def layout_records(self) -> list[dict[str, str] | None]:
        """Each run's files as the patch filter reads headers, so it loads one run per layout."""
        return [
            None
            if ".npy" in (a[-4:].lower(), b[-4:].lower())
            else {"primary_path": a, "target_path": b}
            for a, b in self._pairs
        ]

    def __len__(self) -> int:
        return len(self._core)

    def dry_iter(self) -> list[Subject]:
        """Metadata-only shells for the Queue's epoch length, as the owner's."""
        stub = torch.zeros(1, 1, 1, 1)
        return [Subject(input=ScalarImage(tensor=stub)) for _ in range(len(self))]

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        if idx in self._no_target:
            path = self._no_target[idx]
            raise FileNotFoundError(
                f"FMRIBoldSeriesDataset: no sibling target for {str(path)!r} "
                f"(expected suffix {self.target_suffix!r}). Refusing to fall back "
                "to target = input, which both fMRI strategies minimise trivially."
            )
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        for name, path in zip(("input", "target"), self._pairs[idx], strict=True):
            if not path.lower().endswith(".npy"):
                if path not in self._affines:
                    self._affines[path] = read_nifti_geometry(path)[1]
                subject[name].affine = self._affines[path].copy()
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject
