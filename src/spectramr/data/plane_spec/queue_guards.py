"""The train patch queue's build-time guards, shared by the torchio queue builder and the plane.

A subject smaller than the patch would yield an empty patch (F10/E35), a filter that drops every
subject would reach the sampler as ``num_samples=0``, a dataset without ``dry_iter`` crashes the
queue's epoch length at the first step, and an epoch of fewer patches than one batch yields zero
batches under ``drop_last=True``. Each guard raises (or drops, with a warning) before a queue is
built.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from spectramr.data.plane_spec.patch_plan import record_hwd
from spectramr.data.readers.parallel_headers import map_headers
from spectramr.data.reference_volume import is_nifti_path

logger = logging.getLogger(__name__)

__all__ = [
    "KeptSubjects",
    "filter_patch_compatible_subjects",
    "first_per_layout",
    "header_layouts",
    "patch_fit",
    "record_fits",
    "require_a_subject_fits",
    "require_batches_per_epoch",
    "require_dry_iter",
    "subject_count",
]


def subject_count(dataset) -> int | None:
    """``len(dataset)``, or None for a streaming dataset whose length is not knowable."""
    try:
        return len(dataset)
    except TypeError:
        return None


def patch_fit(patch_size: tuple, pads_smaller_slices: bool) -> tuple:
    """The extent a subject must cover: the patch, or only its depth when smaller slices are
    zero-padded to it (a digital-twin plan)."""
    patch_3d = tuple(patch_size) + (1,) * (3 - len(patch_size))
    return (1, 1, patch_3d[2]) if pads_smaller_slices else tuple(patch_size)


def record_fits(record: dict, patch_size: tuple) -> bool:
    """Whether an index record's ``shape`` covers ``patch_size`` (a patch below 3-D gets depth 1)."""
    ph, pw, pd = tuple(patch_size) + (1,) * (3 - len(patch_size))
    h, w, d = record_hwd(record)
    return h >= ph and w >= pw and (pd <= 1 or d >= pd)


def require_dry_iter(dataset: object, role: str) -> None:
    """Raise when a queued dataset lacks ``dry_iter``, which the queue's epoch length calls.

    Without it the first training step fails with ``'<Dataset>' object has no attribute
    'dry_iter'`` (the 2026-06 oracle_bssfp / exp_vf_29 incident).
    """
    if not callable(getattr(dataset, "dry_iter", None)):
        raise TypeError(
            f"{role} dataset {type(dataset).__name__} cannot be wrapped in a "
            f"tio.Queue: it has no dry_iter() method, which "
            f"tio.Queue.iterations_per_epoch requires. Add a dry_iter() returning "
            f"a length-correct list of stub tio.Subject shells (mirror "
            f"OracleBssfpDataset.dry_iter)."
        )


def _subject_fits(subject: Any, patch_3d: tuple) -> bool:
    """Whether every image of a loaded subject covers ``patch_3d``."""
    images = (getattr(subject[name], "data", None) for name in subject.get_images_names())
    return all(
        s >= p
        for data in images
        if data is not None
        for s, p in zip(tuple(data.shape[-3:]), patch_3d, strict=False)
    )


def _kspace_layout(record: dict) -> tuple[list[tuple], Any] | None:
    from spectramr.data.m4raw.reads import _read_kspace_shape

    shape = _read_kspace_shape(record["primary_path"])
    if shape is None or len(shape) < 3:
        return None
    depth = shape[0] if record.get("slice_index") is None else 1
    extents = [(shape[-2], shape[-1], depth)]
    return extents, (shape, depth)


def _nifti_layout(record: dict) -> tuple[list[tuple], Any] | None:
    """On-disk ``(X, Y[, Z[, C]])`` is served as ``(C, X, Y, Z)``, never reoriented by the reader."""
    from spectramr.data.affine_ops import axcodes
    from spectramr.data.nifti_export import zooms_from_affine
    from spectramr.data.readers.headers import nifti_header

    extents, key = [], []
    sliced = record.get("slice_index") is not None
    for path in (record["primary_path"], record.get("target_path")):
        if path is None:
            continue
        try:
            header = nifti_header(Path(path))[0]
            # A transform may reorient or resample, so its output depends on the affine too.
            zooms = tuple(round(z, 5) for z in zooms_from_affine(header.affine))
            codes = axcodes(header.affine)
        except (OSError, ValueError, RuntimeError):
            return None  # the load that follows raises the file's own error
        if not 2 + sliced <= len(header.shape) <= 4:
            return None
        x, y, z = (*header.shape, 1)[:3]
        extents.append((x, y, 1 if sliced else z))
        key.append((header.shape, sliced, codes, zooms))
    return extents, tuple(key)


def _header_layout(record: Any) -> tuple[list[tuple], Any] | None:
    """``(extents, key)`` from the headers of ``record``'s files: the ``(H, W, D)`` of each image
    it can serve, and what the transform's output extent depends on. None when they do not tell."""
    if not isinstance(record, dict) or record.get("primary_path") is None:
        return None
    nifti = is_nifti_path(record["primary_path"])
    return _nifti_layout(record) if nifti else _kspace_layout(record)


def header_layouts(dataset: Any) -> list[tuple[list[tuple], Any] | None] | None:
    """Per item, its :func:`_header_layout`; None without a one-to-one index."""
    index = getattr(dataset, "index", None)
    if not isinstance(index, list) or len(index) != len(dataset):
        return None
    return map_headers(_header_layout, index)


def first_per_layout(keys: list[Any]) -> dict[Any, int]:
    """The first item of each distinct layout key; an item whose key is None is left out."""
    first: dict[Any, int] = {}
    for i, key in enumerate(keys):
        if key is not None:
            first.setdefault(key, i)
    return first


def _fits_by_header(dataset: Any, patch_3d: tuple) -> dict[int, bool]:
    """Whether each item fits, for the items their file headers settle.

    One subject per distinct layout is loaded, since the transform may pad, resample or crop. When
    it fits, so does every file of that layout; when it does not, the others stay unsettled.
    """
    layouts = header_layouts(dataset)
    if layouts is None:
        return {}
    keys = [None if layout is None else layout[1] for layout in layouts]
    first = first_per_layout(keys)
    checked = {i: _subject_fits(dataset[i], patch_3d) for i in first.values()}
    if getattr(dataset, "skip_nan_samples", False) and (None in keys or not all(checked.values())):
        return checked  # an item with NaNs serves another record, perhaps a small one
    return checked | {i: True for i, k in enumerate(keys) if k is not None and checked[first[k]]}


class KeptSubjects(Dataset):
    """The items ``kept`` of ``source``, each loaded when it is asked for."""

    def __init__(self, source: Any, kept: list[int]) -> None:
        self.source = source
        self.kept = kept

    def __len__(self) -> int:
        return len(self.kept)

    def __getitem__(self, i: int) -> Any:
        return self.source[self.kept[i]]

    def served_items(self, order: list[int]) -> tuple[Any, list[int]]:
        return self.source, [self.kept[i] for i in order]

    def dry_iter(self) -> list[Any]:
        shells = self.source.dry_iter()
        return [shells[i] for i in self.kept]


def filter_patch_compatible_subjects(dataset, patch_size: tuple, subjects_dataset: Any = None):
    """Drop subjects whose spatial extent is smaller than ``patch_size``.

    A volume with fewer slices than ``patch_size[2]`` made ``UniformSampler`` yield an empty
    patch, which crashed downstream with ``5D target_batch has a zero-sized dim`` (F10/E35).

    With per-record ``shape`` metadata in ``dataset.index`` the dataset's own index is reduced in
    place, loading no voxels: probing a lazy dataset materialises the corpus (1024 M4Raw volumes
    x 38 MB, the F-OOM of 2026-06-08). Index records are the raw-file shape (``[S, C, H, W]``);
    H/W are the trailing axes and the slice axis the leading one, which only constrains 3-D
    patches. Without that metadata (manifest v1 records none) the HDF5 or NIfTI file headers
    are read, and only a subject they do not settle is loaded. When one is dropped the others are
    served through :class:`KeptSubjects`; a dataset without a length is listed into ``subjects_dataset``
    (default: the plane's ``SubjectsDataset``), its transform already applied.
    """
    # Torchio stores (C, H, W, D) even for 2-D patches, so a 2-element patch gets depth 1.
    patch_size_3d = tuple(patch_size) + (1,) * (3 - len(patch_size))

    index = getattr(dataset, "index", None)
    if (
        isinstance(index, list)
        and len(index) == len(dataset)
        and all(isinstance(r, dict) and r.get("shape") and len(r["shape"]) >= 2 for r in index)
    ):
        keep_idx = [i for i, r in enumerate(index) if record_fits(r, patch_size)]
        dropped = len(index) - len(keep_idx)
        if dropped:
            logger.warning(
                f"[QUEUE] F10/E35: dropped {dropped} subject(s) with spatial "
                f"extent < patch_size={patch_size} (from manifest shape, no "
                f"voxel load)."
            )
            dataset.index = [index[i] for i in keep_idx]
        return dataset

    # Index by len() when known: a modulo-wrapping __getitem__ never raises the IndexError that
    # ends plain iteration; a streaming dataset without a length has only that protocol.
    n = subject_count(dataset)
    if n is None:
        subjects = list(dataset)
        keep = [s for s in subjects if _subject_fits(s, patch_size_3d)]
        dropped = len(subjects) - len(keep)
    else:
        settled = _fits_by_header(dataset, patch_size_3d)
        fits = [
            settled[i] if i in settled else _subject_fits(dataset[i], patch_size_3d)
            for i in range(n)
        ]
        dropped = fits.count(False)
    if dropped:
        logger.warning(
            f"[QUEUE] F10/E35: dropped {dropped} subject(s) with "
            f"spatial extent < patch_size={patch_size}. Configure a "
            f"smaller patch_size or filter the manifest upstream to "
            f"silence this warning."
        )
    if dropped == 0:
        return dataset
    if n is not None:
        return KeptSubjects(dataset, [i for i, ok in enumerate(fits) if ok])
    if subjects_dataset is None:
        from spectramr.data.plane.loader import SubjectsDataset

        subjects_dataset = SubjectsDataset
    return subjects_dataset(keep)


def require_a_subject_fits(role: str, before: int | None, dataset, patch_size) -> None:
    """Raise when the patch filter left ``role`` with no subject, naming the patch and the extents.

    Without it the empty dataset reaches the sampler as ``num_samples=0``, which names neither
    the patch nor the volumes that were too small for it.
    """
    if not before or subject_count(dataset) != 0:
        return
    raise ValueError(
        f"All {before} {role} subject(s) are smaller than patch_size={tuple(patch_size)} on at "
        "least one axis, so none can be sampled. Declare a patch_size every volume covers "
        "(see the [QUEUE] drop warning above for the per-run count), or drop the axis that "
        "exceeds the data (a 1 on the depth axis makes the patch 2-D)."
    )


def require_batches_per_epoch(dataset, samples_per_volume: int, batch_size: int) -> None:
    """Raise when an epoch of ``n_subjects x samples_per_volume`` patches is under one batch.

    The training loader drops the trailing partial batch, so such an epoch takes no optimizer
    step and the run would report success (pitfall #10).
    """
    n_subjects = subject_count(dataset)
    if n_subjects is None:
        return
    patches_per_epoch = n_subjects * samples_per_volume
    if patches_per_epoch < batch_size:
        raise ValueError(
            f"[QUEUE] Training epoch would yield ZERO batches: "
            f"{n_subjects} subject(s) x samples_per_volume="
            f"{samples_per_volume} = {patches_per_epoch} patch(es), "
            f"which is fewer than batch_size={batch_size} and the "
            "training loader drops the trailing partial batch. Lower "
            "data.loader.batch_size, raise "
            "data.modes.train.sampler.samples_per_volume, or supply more "
            "training subjects."
        )
