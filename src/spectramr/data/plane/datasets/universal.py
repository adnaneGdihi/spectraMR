"""``UniversalMRIDataset`` on the plane: the owner's constructor
over a Rust index and item core.

Python resolves configuration once, at construction: each record's stamps (``has_target``, ids,
``contrast_idx``, field strengths, the filename ``physics`` vector) and the precision plan. Rust
reads each file's header for the voxel spacing at construction, and serves every item (read of
the record's slice only, held dtype, ``(C, H, W, D)`` layout) with the GIL released; the coil
mode is the first stage each item meets, ``CoilCombineTransform`` at its head mount, which the
source row declares (``spectramr_io/.../datasets/heads.rs``) and the item path applies in Rust, before
``transform``.

Ported: ``io_strategy="fastmri_h5"`` with every coil mode and the composable ``coil_plan``;
``io_strategy="nifti"`` (the ``nifti``,
``nifti_paired`` and ``dicom`` routes; kinds ``volume`` (``layout="universal"``) and ``dicom_series``, one reader
each) with what those routes pass: coil mode ``none``, ``.nii``/``.nii.gz`` files or DICOM files and
folders, whose records name their ``volume`` (``route`` picks the source through ``PLANE_SOURCES``
and a file of the other format raises by name) and, under a nifti ``paired_io_strategy``, its
``target_path`` and ``target_volume``; the rest raises by name. ``num_virtual_coils``,
``svd_calibration_lines``, ``kspace_percentile`` and ``log_scaling`` are the chain's (the owner
stores them unread); a non-default value where the chain does not apply it raises.
``rss_volume_pairing`` (not an owner option) names how ``rss`` brings a whole volume's real RSS back to k-space: ``"slice_interleave"`` is the
owner's (``fft2c`` reads an even slice count as re/im pairs of adjacent slices),
``"zero_imag"`` the correct one; they agree on slice records. ``domain_mix``
(``data.domain.file_mix``, not an owner option): the owner serves a file without ``kspace`` as
an image, so under ``"refuse"`` the index build raises on a list holding both kinds, naming
counts and an example of each; ``"per_file"`` serves each file in its own domain, as the owner.
``image_domain_crop_or_pad`` is served on ``fastmri_h5``: Rust resizes each item's k-space
through its image before the coil head and reads the voxel spacing for the resized plane
(allclose to the torch reference); an item that is not k-space raises. A loaded
``sensitivity_path`` and the other io strategies raise ``NotImplementedError`` at construction,
naming the option. ``coil_map_source`` (``coils.keep_measurement``) is served: the maps tensor is
read in Rust, the owner's file checks run once per store file here
(``plane/datasets/coil_maps.py``), and ``missing='estimate'`` raises by name. Differences from
the owner, all earlier refusals: an unmapped contrast, a non-positive field strength, a
composable plan's ``svd``/``gcc`` compression, a non-M4Raw ``file_id`` under a map store and a
store file whose meta does not match raise at construction, not at the item; a record with a
``sensitivity_path`` raises where the owner drops the maps silently (``except Exception``).
Equivalence: bitwise per item (keys and order, dtypes, shapes, bytes, affines, aliasing);
allclose where a coil mode runs an FFT. The item, its images and its ``Subject`` are built in
Rust (one Python object per entry, no ``__init__``). Peak memory: one item's read selection plus
one converted copy.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.core import snapshot_trace
from spectramr.data.encodings import read_nifti
from spectramr.data.index.m4raw_identity import _maps_origin, check_store_file_id
from spectramr.data.index.physics_registry import get_physics_vector
from spectramr.data.m4raw.coil_maps import map_path
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.dataset_views import CoilRecord
from spectramr.data.plane.datasets._source import dataset_index, refuse
from spectramr.data.plane.datasets.coil_maps import calibration_stamp, checked_store_files
from spectramr.data.plane.datasets.universal_route import (
    NIFTI_SOURCE,
    NIFTI_STRATEGIES,
    nifti_source,
)
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.coil_plan import CoilPlan
from spectramr.data.plane_spec.dataset_options import fastmri_options
from spectramr.data.plane_spec.rules import rule
from spectramr.data.precision import active_precision, precision_options
from spectramr.data.stage_common.traced_members import plane
from spectramr.data.staging.plane_sources import PLANE_SOURCES

SOURCE = PLANE_SOURCES["kspace"]
_PORTED_STRATEGIES = ("fastmri_h5",)


def _file_id(record: dict[str, Any]) -> str:
    return record.get("file_id", Path(str(record["primary_path"])).stem)


def _scalar(value: float) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


class UniversalMRIDataset(torch.utils.data.Dataset):
    """One item per record: a file, or one leading-axis slice of it (``slice_index``)."""

    _plane_transform_last = True
    #: The head stage, on a view whose caller runs it (``plane/dataset_views.py``).
    coil_head: Any = None

    def __init__(
        self,
        index: list[dict[str, Any]],
        io_strategy: str = "fastmri_h5",
        transform: Callable | None = None,
        paired_io_strategy: str | None = None,
        load_sensitivity: bool = True,
        coil_processing_mode: str = "none",
        num_virtual_coils: int = 4,
        svd_calibration_lines: int | None = None,
        coil_plan: CoilPlan | None = None,
        normalize_kspace: bool = False,
        kspace_percentile: float = 0.99,
        log_scaling: bool = False,
        contrast_map: dict[str, int] | None = None,
        target_field_strength: float | None = None,
        record_field_strength: bool = False,
        image_domain_crop_or_pad: tuple[int, int] | None = None,
        coil_map_source: Any = None,
        *,
        rss_volume_pairing: str = rule("dataset.rss_volume_pairing").value,
        route: str | None = None,
        domain_mix: str = "refuse",
    ):
        from spectramr.data.index.contrasts import resolve_contrast_idx, resolve_field_strength

        self._refuse_unapplied_normalization(normalize_kspace, transform)
        maps = coil_map_source
        nifti = io_strategy in NIFTI_STRATEGIES
        if nifti:
            nifti_src = nifti_source(
                index, paired_io_strategy, coil_processing_mode, coil_plan, maps, route
            )
            if image_domain_crop_or_pad is not None and index:
                raise ValueError(
                    "data.processing.image_domain_crop_or_pad resizes raw k-space, but "
                    "this record served an image. Drop the knob or serve k-space."
                )
        unserved = [] if nifti else [
            (name, value)
            for name, value, hit in (
                ("io_strategy", io_strategy, io_strategy not in _PORTED_STRATEGIES),
                ("paired_io_strategy", paired_io_strategy, paired_io_strategy is not None),
                ("coil_maps_missing", maps and maps.missing, maps and maps.missing != "raise"),
            )
            if hit
        ]
        refuse(SOURCE, unserved)
        coil_processing_mode, fastmri_opts = fastmri_options(
            coil_plan,
            coil_processing_mode,
            maps=maps is not None,
            rss_volume_pairing=rss_volume_pairing,
            domain_mix=domain_mix,
            image_domain_crop_or_pad=image_domain_crop_or_pad,
            precision=active_precision(),
            inert={
                "normalize_kspace": normalize_kspace,
                "kspace_percentile": kspace_percentile,
                "log_scaling": log_scaling,
                "num_virtual_coils": num_virtual_coils,
                "svd_calibration_lines": svd_calibration_lines,
            },
        )
        self.index = index
        self.transform = transform
        self.coil_processing_mode = coil_processing_mode
        self.normalize_kspace = normalize_kspace
        self.kspace_percentile = kspace_percentile
        self.log_scaling = log_scaling
        self.contrast_map = contrast_map or None
        target_field = resolve_field_strength(target_field_strength)

        entries: list[tuple] = []
        origins: dict[str, tuple[str, str]] = {}
        if maps is not None:
            ids = [check_store_file_id(str(_file_id(r))) for r in index]
            checked_store_files(maps, ids)
        for record in index:
            if load_sensitivity and record.get("sensitivity_path") is not None:
                refuse(NIFTI_SOURCE if nifti else SOURCE, [("sensitivity_path", True)])
            primary = str(record["primary_path"])
            meta: list[tuple[str, Any]] = [
                ("physics", get_physics_vector(Path(primary).name).numpy()),
                ("source_path", primary),
                ("has_target", record.get("pairing_status") != "unpaired_ulf"),
                ("path", primary),
                ("file_id", _file_id(record)),
            ]
            if record.get("subject_id") is not None:
                meta.append(("subject_id", str(record["subject_id"])))
            contrast_idx = resolve_contrast_idx(record, self.contrast_map)
            if contrast_idx is not None:
                meta += [("contrast_idx", int(contrast_idx)), ("contrast_id", int(contrast_idx))]
            if target_field is not None:
                meta.append(("field_strength_target", _scalar(float(target_field))))
            if record_field_strength and record.get("field_strength") is not None:
                b0 = float(record["field_strength"])
                if b0 <= 0.0:
                    raise ValueError(f"{primary}: field_strength {b0} T is not > 0")
                meta.append(("field_strength", _scalar(b0)))
            slice_index = record.get("slice_index")
            group = str(record.get("subject_id") or record.get("file_id") or Path(primary).stem)
            links = [] if maps is None else self._map_link(maps, meta, origins)
            if nifti and paired_io_strategy and record.get("target_path") is not None:
                links.append(("target", str(record["target_path"])))
            entries.append((primary, slice_index, group, links, meta, self._volumes(record, meta, links)))

        if nifti:
            self._core = dataset_index(nifti_src, entries, precision_options(active_precision()))
            return
        self._core = dataset_index(SOURCE, entries, fastmri_opts)

    @staticmethod
    def _volumes(record: dict[str, Any], meta: list, links: list) -> list[tuple[str, str]]:
        """Which volume of its DICOM folder each side of ``record`` is; the item says its own."""
        if record.get("volume") is not None:
            meta.append(("dicom_volume", record["volume"]))
        sides = ("volume", "target_volume") if "target" in dict(links) else ("volume",)
        return [(side, record[side]) for side in sides if record.get(side) is not None]

    @staticmethod
    def _map_link(source: Any, meta: list, origins: dict[str, tuple[str, str]]) -> list:
        """``attach_store_maps``'s stamps appended to ``meta``, and the item's store-file link."""
        file_id = dict(meta)["file_id"]
        path = str(map_path(source.root, file_id))
        if file_id not in origins:
            origins[file_id] = _maps_origin(source, file_id)
        estimated_from, includes_record = origins[file_id]
        meta += [
            ("coil_maps_source", f"file:{path}"),
            ("coil_maps_estimated_from", estimated_from),
            ("coil_maps_include_record", includes_record),
            calibration_stamp(source),
        ]
        return [("coil_maps", path)]

    @classmethod
    def refuse_unbuilt(cls, **kwargs: Any) -> None:
        """The owner's refusal for a split that is not built: only the transform is checked."""
        bound = inspect.signature(cls.__init__).bind(None, **kwargs)
        bound.apply_defaults()
        args = bound.arguments
        cls._refuse_unapplied_normalization(args["normalize_kspace"], args["transform"])

    @staticmethod
    def _refuse_unapplied_normalization(normalize_kspace: bool, transform: Any) -> None:
        if normalize_kspace and transform is None:
            raise ValueError(
                "[UniversalMRIDataset] normalize_kspace=True but no transform was "
                "supplied. K-space normalization is performed by "
                "KSpaceNormalizationTransform, not by the dataset -- the dataset "
                "matches and serves. Pass the built transform pipeline, or set "
                "normalize_kspace=False."
            )

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def __len__(self) -> int:
        return len(self._core)

    def coil_record(self) -> CoilRecord:
        """The snapshot record of the coil head."""
        params = {"coil_processing_mode": self.coil_processing_mode}
        return CoilRecord("fastmri_coil_processing", {"primary": "input"}, params)

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        if snapshot_trace.is_active() and self.coil_head is None:
            name, keys, params = self.coil_record()
            shown = {label: plane(subject[key].data) for label, key in keys.items()}
            snapshot_trace.record("loader", name, shown, params=params)
        if self.transform:
            subject = call_fresh(self.transform, subject)
        return subject

    def dry_iter(self) -> list[Subject]:
        """Metadata-only shells for the Queue's epoch length, as the owner's."""
        stub = torch.zeros(1, 1, 1, 1)
        shells = []
        for record in self.index:
            path = str(record.get("primary_path", record.get("path", "unknown")))
            shells.append(
                Subject(
                    input=ScalarImage(tensor=stub),
                    path=path,
                    file_id=record.get("file_id", Path(path).stem),
                )
            )
        return shells
