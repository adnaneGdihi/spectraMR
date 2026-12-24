"""Small synthetic manifest v1 files, written by the crate itself (``spectramr_io.manifest_build``).

Tests never hand-write a v1 manifest: the crate owns the schema, so a fixture it scanned is the
only one guaranteed to be read back. The ``npy_slices`` profile needs nothing but ``.npy`` files.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

#: Writes one data file at the given path (the default leaves it empty: the scan reads names only).
Writer = Callable[[Path], None]


def build_npy_manifest(
    root: Path, subjects: int = 4, per_subject: int = 2, contrast: str = "T1w", start: int = 1
) -> Path:
    """A ``sub-XX/sub-XX_<contrast>_<k>.npy`` tree under ``root/data`` and its v1 manifest.

    A second call on the same ``root`` adds files and rescans the whole tree.
    """
    import spectramr_io as io

    data = root / "data"
    for s in range(start, start + subjects):
        sub = data / f"sub-{s:02d}"
        sub.mkdir(parents=True, exist_ok=True)
        for k in range(per_subject):
            np.save(sub / f"sub-{s:02d}_{contrast}_{k}.npy", np.zeros((4, 4), np.float32))
    out = root / "manifest.json"
    io.manifest_build(str(data), "npy_slices", out=str(out))
    return out


def rewrite(path: Path, out: Path, **changes) -> Path:
    """A copy of the manifest at ``path`` with top-level keys replaced (``None`` deletes one)."""
    doc = json.loads(path.read_text())
    for key, value in changes.items():
        if value is None:
            doc.pop(key, None)
        else:
            doc[key] = value
    out.write_text(json.dumps(doc))
    return out


def _touch(path: Path) -> None:
    path.touch()


#: The root-relative directories a profile's ``scan.exclude_dirs`` prunes; the crate refuses one
#: that is absent from the tree, so a fixture creates them empty (mirrors the crate's profiles).
PROFILE_EXCLUDED = {
    "m4raw_data_slicechunked": ("gre_data", "motion"),
    "brain_fastmri": ("sim2rank_data",),
    "knee_fastmri": ("multicoil_test", "singlecoil_test"),
    "ulf_paired_64mt_3t": ("Data/3T_data/3T data", "Data/64mT_data/64mT data"),
}


def build_profile_manifest(data_root: Path, profile: str, out: Path | None = None) -> Path:
    """The crate's v1 manifest of the tree at ``data_root`` scanned as ``profile``."""
    import spectramr_io as io

    for name in PROFILE_EXCLUDED.get(profile, ()):
        (data_root / name).mkdir(parents=True, exist_ok=True)
    out = out or data_root.parent / f"{profile}.json"
    io.manifest_build(str(data_root), profile, out=str(out))
    return out


def m4raw_tree(
    root: Path,
    files: Iterable[tuple[str, str, str, int]],
    *,
    writer: Writer = _touch,
) -> list[Path]:
    """``m4raw_data_slicechunked``-shaped files: ``multicoil_<split>/multicoil_<split>/<session>_<C><NN>.h5``.

    ``files`` holds ``(split, session, contrast, repetition)``; ``session`` is ten digits,
    ``contrast`` one of ``T1``/``T2``/``FLAIR``. ``writer`` fills each file (an h5 with k-space).
    """
    paths = []
    for split, session, contrast, rep in files:
        d = root / f"multicoil_{split}" / f"multicoil_{split}"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{session}_{contrast}{rep:02d}.h5"
        writer(path)
        paths.append(path)
    return paths


def build_m4raw_manifest(
    root: Path,
    files: Iterable[tuple[str, str, str, int]],
    *,
    writer: Writer = _touch,
    out: Path | None = None,
) -> Path:
    """An M4Raw tree under ``root/data`` (see :func:`m4raw_tree`) and its v1 manifest."""
    m4raw_tree(root / "data", files, writer=writer)
    return build_profile_manifest(
        root / "data", "m4raw_data_slicechunked", out or root / "m4raw.json"
    )


def ulf_paired_tree(
    root: Path,
    subjects: Iterable[str],
    *,
    contrasts: Iterable[str] = ("T1w",),
    unpaired: Iterable[str] = (),
    sessions: int = 1,
    writer: Writer = _touch,
) -> None:
    """``ulf_paired_64mt_3t``-shaped NIfTI: ``Data/64mT_data`` inputs and ``Data/3T_data`` targets.

    Every subject in ``subjects`` gets a 3T ``acq-highres`` target per contrast (so its 64 mT
    scans are ``paired``); a subject in ``unpaired`` gets 64 mT scans only (``unpaired_ulf``).
    """
    contrasts = tuple(contrasts)
    for sub in (*subjects, *unpaired):
        for ses in range(1, sessions + 1):
            d = root / "Data" / "64mT_data" / f"sub-{sub}" / f"ses-{ses:02d}" / "anat"
            d.mkdir(parents=True, exist_ok=True)
            for c in contrasts:
                writer(d / f"sub-{sub}_ses-{ses:02d}_run-1_{c}.nii.gz")
    for sub in subjects:
        d = root / "Data" / "3T_data" / f"sub-{sub}" / "anat"
        d.mkdir(parents=True, exist_ok=True)
        for c in contrasts:
            writer(d / f"sub-{sub}_acq-highres_{c}.nii.gz")


def build_ulf_manifest(
    root: Path, subjects: Iterable[str], *, out: Path | None = None, **kw
) -> Path:
    """A ULF paired tree under ``root/data`` (see :func:`ulf_paired_tree`) and its v1 manifest."""
    ulf_paired_tree(root / "data", subjects, **kw)
    return build_profile_manifest(root / "data", "ulf_paired_64mt_3t", out or root / "ulf.json")


def build_fastmri_brain_manifest(
    root: Path,
    files: Iterable[tuple[str, str, str]],
    *,
    writer: Writer = _touch,
    out: Path | None = None,
) -> Path:
    """``brain_fastmri``-shaped files ``multicoil_<split>/file_brain_<C>_<n>_<id>.h5`` and their manifest.

    ``files`` holds ``(split, contrast, scan_id)``; ``contrast`` is e.g. ``AXT1``/``AXT2``/``AXFLAIR``
    and ``scan_id`` all digits (it is the record's subject).
    """
    data = root / "data"
    for i, (split, contrast, scan_id) in enumerate(files):
        d = data / f"multicoil_{split}"
        d.mkdir(parents=True, exist_ok=True)
        writer(d / f"file_brain_{contrast}_{200 + i}_{scan_id}.h5")
    return build_profile_manifest(data, "brain_fastmri", out or root / "brain_fastmri.json")
