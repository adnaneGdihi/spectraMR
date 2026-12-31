"""Scanner files to a training set: the converted volumes and the manifest v1 that lists them.

Vendor images become NIfTI volumes for ``dataset_type: nifti``; raw k-space becomes ``.h5`` files for
``dataset_type: kspace``. DICOM is refused: ``dataset_type: dicom`` reads it where it lies. The subject
of a scan is its parent folder, so that the scans of one person cannot fall on both sides of a split.
Folders are often named for people: ``subjects="numbered"`` writes ``sub-0001``, ... instead, and the
names into a key file of their own.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectramr.data.index.manifest_v1 import write_v1
from spectramr.data.scan_import.convert import (
    DICOM,
    ImportedVolume,
    ImportOptions,
    import_scan,
    is_kspace,
    refuse_dicom,
    scan_reader,
    scans_in,
    unique_stems,
    volume_names,
)
from spectramr.data.scan_import.identity import KeyFile, numbered_subjects

SUBJECTS = ("folder", "numbered")
MANIFEST = "manifest.json"
IMAGES_AT_ONCE = 4
#: Kind of file -> the dataset type that reads it and the profile whose layout its manifest has.
_KINDS = {False: ("nifti", "flat_nifti"), True: ("kspace", "brain_fastmri")}


@dataclass(frozen=True)
class ImportResult:
    manifest: Path
    dataset_type: str
    files: list[Path]
    subjects: list[str]
    key: Path | None = None  # which folder and scan each number stands for


def import_scans(
    inputs: Sequence[Path],
    output: Path,
    options: ImportOptions,
    *,
    contrast: str | None = None,
    subjects: str = "folder",
) -> ImportResult:
    """Convert every scan of ``inputs`` (scans, or folders of them) into ``output``.

    Raises:
        ValueError: nothing is a scan, images and k-space are mixed, k-space comes without
            ``contrast``, ``output`` holds a manifest, two scans would share a name, or a scan
            cannot be served.
    """
    if subjects not in SUBJECTS:
        raise ValueError(f"subjects must be one of {SUBJECTS}, got {subjects!r}")
    if (output / MANIFEST).exists():
        raise ValueError(f"{output / MANIFEST} exists; import into a new folder")
    scans = [
        s.resolve() for given in inputs for s in (scans_in(given) if given.is_dir() else [given])
    ]
    readers = {s: scan_reader(s) for s in scans}
    unread = [str(s) for s, reader in readers.items() if reader is None]
    if unread or not scans:
        raise ValueError(f"no scan at {unread or [str(p) for p in inputs]}")
    for scan in (s for s, reader in readers.items() if reader == DICOM):
        refuse_dicom(scan)
    kinds = {is_kspace(str(reader)) for reader in readers.values()}
    if len(kinds) > 1:
        raise ValueError(
            f"images and raw k-space are imported apart: {sorted(set(map(str, readers.values())))}"
        )
    kspace = kinds.pop()
    if kspace and contrast is None:
        raise ValueError("raw k-space needs --contrast: a raw file does not name it")
    dataset_type, profile = _KINDS[kspace]
    scans, rows, files, key_path = list(readers), [], [], None
    numbered = subjects == "numbered"
    if numbered:
        owners, stems, key = numbered_subjects(scans)
        KeyFile(output, "subject").require_new()
    else:
        owners, stems = {s: s.parent.name for s in scans}, unique_stems(scans)

    def convert(scan: Path) -> list[ImportedVolume]:
        name_of = volume_names(stems[scan], options, f"_{contrast}" if contrast else "")
        return import_scan(scan, output, name_of, options, record_source=not numbered)

    # A raw scan can fill the memory by itself, so those are taken one by one.
    with ThreadPoolExecutor(1 if kspace else IMAGES_AT_ONCE) as pool:
        converted = list(pool.map(convert, scans))
    for scan, volumes in zip(scans, converted, strict=True):
        for volume in volumes:
            files.append(volume.path)
            row: dict[str, Any] = {"path": volume.path.name, "subject_id": owners[scan]}
            rows.append({**row, "contrast": contrast or volume.volume})
    if numbered:
        key_path = KeyFile(output, "subject").write(key)
    manifest = write_v1("manifest_from_files", output, profile, rows, output / MANIFEST)
    people = sorted({r["subject_id"] for r in rows})
    return ImportResult(manifest, dataset_type, files, people, key_path)


__all__ = ["MANIFEST", "SUBJECTS", "ImportResult", "import_scans"]
