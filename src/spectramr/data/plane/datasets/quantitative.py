"""``QuantitativeMapDataset`` on the plane: the owner's constructor over a Rust index and item core
(``spectramr_io/.../datasets/quantitative.rs``, old name ``quantitative`` of the ``volume`` kind's member
``maps``).

The options come from ``quantitative_options`` (the owner's ``enabled`` and ``target_maps``
refusals), the derivation ``build_plane_spec`` calls too; the shell keeps the owner's
``input_source`` check and resolves each record's ``subject_id`` and ``file_id`` defaults once.
A record with no ``input_paths`` or without a declared map raises the owner's ``ValueError`` or
``KeyError`` at its item. A record's ``b_values`` and other scan values of its
own (``scan_records.RECORD_SERIES``) are served as a ``(C,)`` tensor, one per input channel, and its ``quantitative.input_maps`` as ``input_map_<name>`` with 0 where a voxel holds no
finite value (a water line far outside every offset). ``input_holds: complex`` joins the record's
``phase_paths`` to its images as real and imaginary channels in turn. A ``chi`` record's field map is served with 0 outside its finite region, and that region as
``mask`` (:mod:`spectramr.data.index.susceptibility_records`). Rust reads a DICOM directory through ``dicom_series``' reader and a
NIfTI file through ``universal_nifti``'s (``.npy`` and ``.pt`` ``as_float``, as ``_load_volume``),
concatenates the contrasts as ``input``, serves each map by name (min-max scaled under
``units: normalized``) and ``target``, identity affines, GIL released. Refused by name:
``units: normalized`` on a float16 map, and a complex NIfTI. Equivalence: bitwise against the
owner, except where those readers differ from ``_load_volume`` (a DICOM directory is (1, x, y, z),
not (1, slice, row, column); a rescaled DICOM series under
``header`` is held float64; a scaled NIfTI is served in every mode; a 4-D NIfTI is
``(C, X, Y, Z)``; a 5-D one is refused).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.data import QuantitativeConfigSchema
from spectramr.data.encodings import read_nifti
from spectramr.data.index.quantitative_records import (
    INPUT_MAP_KEYS,
    UNMEASURED,
    check_input_source,
    input_map_paths,
    phase_paths,
    with_phase,
)
from spectramr.data.index.scan_records import RECORD_SERIES, check_same_grid, record_series
from spectramr.data.index.susceptibility_records import (
    check_susceptibility_geometry,
    field_and_region,
)
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.dataset_options import quantitative_options
from spectramr.data.precision import active_precision
from spectramr.data.splits.split_guard import file_records
from spectramr.data.staging.plane_sources import PLANE_SOURCES

SOURCE = PLANE_SOURCES["quantitative"]


class QuantitativeMapDataset(torch.utils.data.Dataset):
    """Yields plane Subjects with input contrasts and named quantitative maps."""

    _plane_transform_last = True

    def __init__(
        self,
        index: list[dict[str, Any]],
        quantitative_config: QuantitativeConfigSchema,
        transform: Callable | None = None,
    ):
        options = quantitative_options(quantitative_config, precision=active_precision())
        self.index = index
        self.config = quantitative_config
        self.transform = transform
        maps = [str(m) for m in quantitative_config.target_maps]
        check_input_source(self.config, index, maps)
        check_susceptibility_geometry(self.config, index)
        input_maps = [str(m) for m in quantitative_config.input_maps]
        self._input_map_keys = [INPUT_MAP_KEYS[m] for m in input_maps]
        self._refusals: dict[int, Exception] = {}
        entries = []
        for idx, record in enumerate(index):
            inputs = [str(Path(p)) for p in record.get("input_paths", [])]
            map_paths: dict[str, str] = record.get("map_paths", {})
            subject = record.get("subject_id", f"subj-{idx:06d}")
            meta = [
                ("subject_id", subject),
                (
                    "file_id",
                    record.get("file_id", Path(inputs[0]).stem if inputs else f"row-{idx}"),
                ),
            ]
            # In the stamps so that the digest covers them; served as tensors.
            meta += [(k, " ".join(map(repr, v))) for k, v in record_series(record).items()]
            phases = phase_paths(record, quantitative_config.input_holds)
            meta += [(f"phase_path_{i}", p) for i, p in enumerate(phases)]
            # Stamps too, so the digest covers the files.
            meta += input_map_paths(record, input_maps).items()
            if "chi" in maps and (magnitude := record.get("magnitude_path")):
                # A stamp, so the digest covers it: the core serves the declared maps only.
                meta.append(("magnitude_path", str(magnitude)))
            missing = [m for m in maps if map_paths.get(m) is None]
            if not inputs:
                self._refusals[idx] = ValueError(
                    f"Record {idx} has no 'input_paths'. Expected a non-empty list."
                )
            elif missing:
                self._refusals[idx] = KeyError(
                    f"Quantitative map '{missing[0]}' is declared in "
                    f"quantitative.target_maps but record {idx} "
                    f"(subject={record.get('subject_id', '?')}) has no "
                    f"'map_paths.{missing[0]}'."
                )
            links = [("input", p) for p in inputs[1:]]
            links += [(f"map:{m}", str(map_paths[m])) for m in maps if m not in missing]
            entries.append((inputs[0] if inputs else "", None, str(subject), links, meta))
        self._core = dataset_index(SOURCE, entries, options)
        self._on_one_grid: set[int] = set()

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
        if idx in self._refusals:
            raise self._refusals[idx]
        if idx not in self._on_one_grid:
            check_same_grid(self._files(idx))
            self._on_one_grid.add(idx)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        for name, (key, *_) in RECORD_SERIES.items():
            if key not in subject:
                continue
            values = torch.tensor([float(v) for v in subject[key].split()])
            channels = subject["input"].data.shape[0]
            if len(values) != channels:
                raise ValueError(
                    f"Record {idx} (subject={subject['subject_id']}) lists {len(values)} "
                    f"{name} for {channels} input volumes."
                )
            subject[key] = values
        for key in self._input_map_keys:
            subject[key] = self._input_map(subject[key], subject["input"], UNMEASURED.get(key, 0.0))
        if self.config.input_holds == "complex":
            self._join_phase(subject, len(self.index[idx]["phase_paths"]))
        if "chi" in self.config.target_maps:
            field, region = field_and_region(
                subject["input"].data, subject["chi"].data, subject["subject_id"]
            )
            affine = subject["input"].affine
            subject["input"] = ScalarImage(tensor=field, affine=affine)
            subject["mask"] = ScalarImage(tensor=region, affine=affine)
            if "magnitude_path" in subject:
                magnitude, _ = read_nifti(subject["magnitude_path"])
                subject["magnitude"] = ScalarImage(tensor=magnitude.float(), affine=affine)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject

    def _files(self, idx: int) -> list[str]:
        """Every volume the item reads, the first input image first."""
        record = self.index[idx]
        maps = [record["map_paths"][name] for name in self.config.target_maps]
        inputs = input_map_paths(record, self.config.input_maps).values()
        own = [record["magnitude_path"]] if record.get("magnitude_path") else []
        phases = phase_paths(record, self.config.input_holds)
        return [str(p) for p in (*record["input_paths"], *phases, *maps, *inputs, *own)]

    @staticmethod
    def _join_phase(subject: Subject, count: int) -> None:
        """Turn the item's magnitudes into complex images with the ``count`` stamped phase files."""
        phase = torch.cat([read_nifti(subject.pop(f"phase_path_{i}"))[0] for i in range(count)])
        images = with_phase(subject["input"].data, phase, subject["subject_id"])
        subject["input"] = ScalarImage(tensor=images, affine=subject["input"].affine)

    @staticmethod
    def _input_map(path: str, images: ScalarImage, unmeasured: float) -> ScalarImage:
        """The map at ``path``, ``unmeasured`` where it is not finite."""
        values, _ = read_nifti(path)
        if values.shape[1:] != images.data.shape[1:]:
            raise ValueError(
                f"{path} has shape {tuple(values.shape[1:])} and the images "
                f"{tuple(images.data.shape[1:])}: put both on one grid."
            )
        values = values.float().where(torch.isfinite(values), unmeasured)
        return ScalarImage(tensor=values, affine=images.affine)

    def dry_iter(self) -> list[Subject]:
        """Subject shells for the Queue's epoch length, as the owner's (no voxels loaded)."""
        stub = torch.zeros(1, 1, 1, 1)
        out: list[Subject] = []
        for record in self.index:
            kwargs: dict[str, Any] = {
                "input": ScalarImage(tensor=stub),
                "subject_id": record.get("subject_id", "unknown"),
                "file_id": record.get("file_id", "unknown"),
            }
            for map_name in self.config.target_maps:
                kwargs[map_name] = ScalarImage(tensor=stub)
            kwargs["target"] = ScalarImage(tensor=stub)
            kwargs.update({key: ScalarImage(tensor=stub) for key in self._input_map_keys})
            if "chi" in self.config.target_maps:
                kwargs["mask"] = ScalarImage(tensor=stub)
                if record.get("magnitude_path"):
                    kwargs["magnitude"] = ScalarImage(tensor=stub)
            out.append(Subject(**kwargs))
        return out
