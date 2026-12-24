"""``M4RawRepetitionDataset`` on the plane: the owner's configuration (``data/m4raw/configuration.py``)
over a Rust index and item core (``spectramr_io/.../datasets/m4raw*.rs``, ``coil_maps.rs``), on both
routes: single-contrast groups and the cross-contrast pairs the owner forms (``m4raw_cross.rs``).

Configuration stays Python and runs once: ``M4RawConfiguration``, the owner's constructor without
its header reads, makes every refusal and the repetition groups. Rust reads each group's first
k-space header (the ``shape`` stamp and the slice records) and serves every item with the GIL released: the record's
slice of each repetition, the NEX target, the extra repetitions, the phase-reference RSS and the
``(2C, H, W, S)`` stacking. Options this class does not serve raise ``NotImplementedError`` by name.
Differences from the owner: a file name without a contrast keyword raises at construction, and an
unreadable group raises unless ``substitute_unreadable_groups`` is set.
Equivalence: bitwise where no FFT or phase rotation sits in the path; allclose otherwise.

``input_repetition: random`` draws in Rust (``datasets/m4raw_draw.rs``), keyed on the active
``draw_scope``'s pass and the item index, rooted on ``pair_seed`` under ``rep_pair`` and
``same_repetition`` and on the scope's root under ``phase_aligned_mean``. The owner draws from NumPy
streams, so the drawn repetitions are distribution-only equal to the owner's; given the same draw
the item is the owner's. Indexing outside a ``draw_scope`` raises under ``random``.

The stores are read once per group in ``m4raw_stores.py``. The split targets (``r2r``,
``nullspace_r2r``) get the measured repetition unsplit; ``mixins/repetition_split.py`` splits it.

Under an active ``snapshot_trace`` the single-contrast route's stages (``m4raw_repetitions``,
``m4raw_input_and_target``, and ``m4raw_coil_processing`` under ``rss``) are recorded, no others.
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.core import snapshot_trace
from spectramr.data.encodings import read_nifti
from spectramr.data.index.m4raw_identity import parse_m4raw_file_id, repetition_group_key
from spectramr.data.index.m4raw_slice_records import expand_to_slice_records
from spectramr.data.m4raw.coil_map_recipe import DEFAULT_RECIPE
from spectramr.data.m4raw.coil_maps import map_path
from spectramr.data.m4raw.configuration import M4RawConfiguration
from spectramr.data.m4raw.constants import _FEDERATED_SOURCE_CONTRAST, _extract_contrast_idx
from spectramr.data.plane._native import native
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.dataset_views import CoilRecord
from spectramr.data.plane.datasets._source import dataset_index, refuse
from spectramr.data.plane.datasets.coil_maps import calibration_stamp, checked_store_files
from spectramr.data.plane.datasets.m4raw_stores import _stored, _stored_shifts
from spectramr.data.plane.image import LabelMap, ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.dataset_options import refuse_inert_chain_options
from spectramr.data.plane_spec.m4raw_dataset_options import m4raw_options, m4raw_unserved
from spectramr.data.precision import active_precision
from spectramr.data.readers.parallel_headers import map_headers
from spectramr.data.stage_common.traced_members import plane
from spectramr.data.staging.plane_sources import PLANE_SOURCES

logger = logging.getLogger(__name__)

SOURCE = PLANE_SOURCES["m4raw"]


def _refuse_unported(kw: dict[str, Any]) -> None:
    """The options the owner serves and the Rust family plans, refused by name there."""
    refuse(SOURCE, m4raw_unserved(kw))


def _at_slice(entry: tuple, slice_index: int) -> tuple:
    """A group's ``entry`` for one of its slices."""
    first, _, subject, links, meta, *derived = entry
    return (first, slice_index, subject, links, [*meta, ("slice_index", slice_index)], *derived)


class M4RawRepetitionDataset(torch.utils.data.Dataset):
    """One item per repetition group, or per (group, slice) under ``slice_level_records``."""

    _plane_transform_last = True

    def __init__(
        self,
        h5_files: list[Path],
        normalize_kspace: bool = False,
        kspace_percentile: float = 0.99,
        transform: Any = None,
        use_repetitions: bool = True,
        coil_processing_mode: str = "rss",
        num_virtual_coils: int = 4,
        single_contrast: bool = False,
        source_layout: str = "stacked",
        stacked_combine: str = "joint",
        source_contrast: str = _FEDERATED_SOURCE_CONTRAST,
        target_contrasts: Any = None,
        log_scaling: bool = False,
        target_mode: str = "complex_mean",
        r2r_covariance_source: str = "committed",
        nex_target_exclude_input: bool = False,
        nex_fallback: str = "error",
        nex_registration: str = "none",
        nex_shift_root: str | Path | None = None,
        nex_shifts_missing: str = "raise",
        slice_level_records: bool = False,
        r2r_whitening: str = "committed",
        emit_alternate_input: bool = False,
        emit_heldout_repetitions: bool = False,
        n2n_pairing: str | None = None,
        coil_maps_root: str | Path | None = None,
        coil_maps_missing: str = "raise",
        noise_fit_support_policy: str = "band",
        noise_covariance_root: str | Path | None = None,
        noise_covariance_missing: str = "raise",
        publish_noise_covariance: bool = False,
        coil_maps_recipe: str = DEFAULT_RECIPE,
        coil_maps_acs_size: int | None = None,
        input_repetition: str = "first",
        phase_encode_axis: int | None = None,
        pair_seed: int | None = None,
        emit_target_alt: bool = False,
        substitute_unreadable_groups: bool = False,
        open_files: bool = True,
    ) -> None:
        args = {k: v for k, v in locals().items() if k not in ("self", "h5_files", "open_files")}
        o = M4RawConfiguration(h5_files, **args)
        _refuse_unported(args)
        refuse_inert_chain_options(
            "M4RawRepetitionDataset",
            normalize_kspace,
            coil_processing_mode,
            kspace_percentile=kspace_percentile,
            log_scaling=log_scaling,
            num_virtual_coils=num_virtual_coils,
            svd_mode=False,
        )
        self.transform = transform
        self.normalize_kspace = normalize_kspace
        self.kspace_percentile = kspace_percentile
        self.log_scaling = log_scaling
        self.use_repetitions = use_repetitions
        self.coil_processing_mode = coil_processing_mode
        self.single_contrast = single_contrast
        self.target_mode = target_mode
        self.input_repetition = o.input_repetition
        self.n2n_pairing = n2n_pairing
        self.slice_level_records = bool(slice_level_records)
        self.substitute_unreadable_groups = bool(substitute_unreadable_groups)
        self._groups: list[dict[str, Any]] = o._groups
        self._loo_declined_reported: set[int] = set()
        if not open_files:
            return
        groups = self._groups
        # The owner's `_attach_shape_metadata`: a pair's source side.
        firsts = [(rec.get("source") or rec["paths"])[0] for rec in groups]
        for rec, shape in zip(groups, map_headers(native.m4raw_kspace_shape, firsts), strict=True):
            if shape is not None:
                rec["shape"] = shape
        if self.slice_level_records:
            self._groups = expand_to_slice_records(groups, native.m4raw_kspace_shape)
        random = o.input_repetition == "random"
        options_for = partial(
            m4raw_options,
            {**args, "input_repetition": o.input_repetition},
            precision=active_precision(),
        )
        self._maps = o._coil_maps
        if self._maps is not None:
            checked_store_files(self._maps, (rec["paths"][0] for rec in groups))
        if single_contrast:
            entries = [self._entry(rec, random, self._maps, _stored(o, rec)) for rec in groups]
        else:
            entries = [self._pair_entry(o, rec) for rec in groups]
        if self.slice_level_records:
            entries = [_at_slice(entries[r["group_index"]], r["slice_index"]) for r in self._groups]
        self._entries, self._options_for = entries, options_for  # `VendorTaggedDataset` re-indexes
        self._core = dataset_index(SOURCE, entries, options_for())

    @staticmethod
    def _entry(
        rec: dict[str, Any], random: bool = False, maps: Any = None, stored: tuple = ([], [])
    ) -> tuple:
        paths = [str(p) for p in rec["paths"]]
        first = Path(paths[0])
        identity = parse_m4raw_file_id(first.stem)
        # Under a drawn input these two name the served file, so each link carries its own.
        rep_index: Any = identity.repetition
        source: Any = paths[0]
        if random:
            rep_index = [parse_m4raw_file_id(Path(p).stem).repetition for p in paths]
            source = paths
        links = [("rep", p) for p in paths]
        meta: list[tuple[str, Any]] = []
        if maps is not None:
            path = str(map_path(maps.root, first.stem))
            links.append(("coil_maps", path))
            meta += [("coil_maps_source", f"file:{path}"), calibration_stamp(maps)]
        covariance, derived = stored
        meta += covariance
        meta += [
            ("contrast_idx", _extract_contrast_idx(first.name)),
            ("file_id", first.stem),
            ("subject_id", identity.subject),
            ("repetition_group", identity.repetition_group),
            ("repetition_index", rep_index),
            ("source_path", source),
            ("contrast", str(rec.get("contrast", "UNKNOWN"))),
            ("kspace_scale", np.asarray(1.0, dtype=np.float32)),
            ("kspace_normalized", False),
        ]
        if derived:
            return (paths[0], None, identity.subject, links, meta, derived)
        return (paths[0], None, identity.subject, links, meta)

    @staticmethod
    def _pair_entry(o: M4RawConfiguration, rec: dict[str, Any]) -> tuple:
        """A federated pair: both sides' files linked by role, the target's stamps in the
        owner's order, each side's repetition group (its log context) and stored shifts."""
        sides = {side: [Path(p) for p in rec[side]] for side in ("source", "target")}
        first = sides["target"][0]
        identity = parse_m4raw_file_id(first.stem)
        links = [(side, str(p)) for side, paths in sides.items() for p in paths]
        meta: list[tuple[str, Any]] = [
            ("contrast_idx", _extract_contrast_idx(first.name)),
            ("file_id", first.stem),
            ("source_path", str(first)),
            ("subject_id", identity.subject),
            ("repetition_group", identity.repetition_group),
            ("repetition_index", identity.repetition),
            ("contrast", str(rec.get("target_contrast", "UNKNOWN"))),
        ]
        derived: list[tuple[str, Any]] = []
        for side, paths in sides.items():
            derived.append((f"group_{side}", repetition_group_key(paths[0].stem)))
            derived += _stored_shifts(o, paths, f"nex_shifts_{side}")
        return (str(first), None, identity.subject, links, meta, derived)

    @classmethod
    def refuse_unbuilt(cls, h5_files: list[Path], **kwargs: Any) -> None:
        """Raise what building this split would raise, without reading a file header."""
        cls(h5_files, open_files=False, **kwargs)

    @property
    def index(self) -> list[dict[str, Any]]:
        """The records behind ``__len__``; each carries the ``shape`` its header gave."""
        return self._groups

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    @property
    def needs_pass_index(self) -> bool:
        return False

    def set_epoch(self, pass_index: int) -> None:
        del pass_index

    def __len__(self) -> int:
        return len(self._core)

    _note_loo_declined = M4RawConfiguration._note_loo_declined

    def _note(self, notes: list[str]) -> None:
        for note in notes:
            if note.startswith("loo_declined:"):
                self._note_loo_declined(int(note.split(":")[1]))
            else:
                logger.warning(note)

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        args = (idx, ScalarImage, Subject, read_nifti, self._note, LabelMap)
        if snapshot_trace.is_active():
            subject, records = self._core.get_traced(*args)
            for name, tensors, params in records:
                shown = {k: None if t is None else plane(t) for k, t in tensors.items()}
                snapshot_trace.record("loader", name, shown, params=params)
        else:
            subject = self._core.get(*args)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject

    def coil_record(self) -> CoilRecord | None:
        keys, mode = {"input": "input", "target": "target"}, self.coil_processing_mode
        one = CoilRecord("m4raw_coil_processing", keys, {"coil_processing_mode": mode})
        return one if self.single_contrast else None

    def dry_iter(self) -> list[Subject]:
        """Metadata-only shells for the Queue's epoch length, as the owner's."""
        stub = torch.zeros(1, 1, 1, 1)
        shells = []
        for group in self._groups:
            target_paths = group.get("target", group.get("source", []))
            file_id = Path(target_paths[0]).stem if target_paths else "unknown"
            shells.append(Subject(input=ScalarImage(tensor=stub), file_id=file_id))
        return shells

    provenance_counts = M4RawConfiguration.provenance_counts
