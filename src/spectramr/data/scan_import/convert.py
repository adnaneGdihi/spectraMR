"""One scanner file or folder into the files the loaders read: NIfTI for images, ``.h5`` for k-space.

Every converted file is recorded beside it (``<name>.json``): the source, its reader, the volume and
the options used.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NoReturn

from spectramr.data.live_exchange import write_kspace_input
from spectramr.data.plane.writers.service import WRITER
from spectramr.data.readers.registry import resolve_reader
from spectramr.data.scan_import.images import IMAGE_READERS, ImageVolume
from spectramr.data.scan_import.lines import LINE_LABELS
from spectramr.data.scan_import.raw import RawVolume, raw_volumes
from spectramr.shared.utils.safe_io import publish_text

#: The reader of DICOM, which the loaders read where it lies: nothing converts it.
DICOM = "dicom"

#: A scan stored as two files, by the reader of the first: the other name is the same scan.
_PARTNER = {".data": ".list", ".rec": ".par"}


@dataclass(frozen=True)
class ImportOptions:
    """``data.scan_import`` with the readout settled for the arm; ``None`` where nothing says."""

    volumes: str | tuple[str, ...] = "single"
    readout_axis: str | None = None
    readout_oversampling: str | None = None
    line_order: str = "declared"


@dataclass(frozen=True)
class ImportedVolume:
    """One converted file."""

    path: Path
    source: Path
    reader: str
    volume: str

    def stamp(self) -> dict[str, str]:
        return {
            "path": str(self.path),
            "source": str(self.source),
            "reader": self.reader,
            "volume": self.volume,
        }


def scan_reader(path: str | Path) -> str | None:
    """The reader of ``path`` when it is a scanner's file or folder, else None."""
    try:
        name = resolve_reader(path).name
    except (ValueError, OSError):
        return None
    return name if name == DICOM or name in IMAGE_READERS or name in LINE_LABELS else None


def is_kspace(reader: str) -> bool:
    return reader in LINE_LABELS


def refuse_dicom(path: Path) -> NoReturn:
    raise ValueError(
        f"{path} is DICOM, which is not converted: the loader reads it where it lies. List the study "
        "with spectramr_io.manifest_build(root, 'dicom_folders', out) and set data.dataset_type: dicom"
    )


def scans_in(folder: Path) -> list[Path]:
    """The scans of ``folder``: itself when it is one, else its files and folders that are.

    A pair stored as two files (``.list``/``.data``, ``.par``/``.rec``) is one scan.
    """
    if scan_reader(folder) is not None:
        return [folder]
    children = sorted(folder.iterdir())
    names = {c.name.lower() for c in children}
    return [
        c
        for c in children
        if scan_reader(c) is not None
        and (c.stem + _PARTNER.get(c.suffix.lower(), "/")).lower() not in names
    ]


def slug(text: str) -> str:
    """``text`` as a part of a file name."""
    return re.sub(r"[^A-Za-z0-9_.+-]+", "-", text).strip("-._") or "volume"


def _volumes(path: Path, reader: str, options: ImportOptions) -> Iterator[ImageVolume | RawVolume]:
    if reader in IMAGE_READERS:
        return IMAGE_READERS[reader](path, options.volumes)
    if options.readout_axis is None:
        raise ValueError(
            f"{path}: set data.scan_import.readout_axis (or --readout-axis) to 'first' or 'last', "
            "the readout axis of the k-space the arm reads"
        )
    return raw_volumes(path, reader, options.line_order, options.volumes)


def volume_names(stem: str, options: ImportOptions, suffix: str = "") -> Callable[[str], str]:
    """The namer ``<stem>[_<volume>]<suffix>``; an only volume keeps the plain stem."""

    def name(volume: str) -> str:
        alone = options.volumes == "single" or volume == "volume"
        return f"{stem}{'' if alone else '_' + slug(volume)}{suffix}"

    return name


def import_scan(
    path: str | Path,
    directory: Path,
    name_of: Callable[[str], str],
    options: ImportOptions,
    *,
    record_source: bool = True,
) -> list[ImportedVolume]:
    """Convert ``path`` into ``directory``, each volume under ``name_of(volume)``.

    ``record_source=False`` leaves the path of the scan, which may name a person, out of the record.

    Raises:
        ValueError: the file is no scan, holds a volume that cannot be served, or two of its
            volumes would share a file name.
        NotImplementedError: the library does not read this variant; its message names it.
    """
    source = Path(path).resolve()
    reader = scan_reader(source)
    if reader is None:
        raise ValueError(f"{source} is no Bruker, Philips, GE, TWIX or ISMRMRD scan")
    if reader == DICOM:
        refuse_dicom(source)
    directory.mkdir(parents=True, exist_ok=True)
    out: list[ImportedVolume] = []
    for volume in _volumes(source, reader, options):
        name = name_of(volume.name)
        target = directory / f"{name}{'.h5' if is_kspace(reader) else '.nii.gz'}"
        if any(v.path == target for v in out):
            raise ValueError(f"{source}: two volumes would be written to {target.name}")
        if isinstance(volume, RawVolume):
            write_kspace_input(
                target, volume.grids, str(options.readout_axis), options.readout_oversampling
            )
            notes = volume.notes
        else:
            WRITER.write_volume(target, volume.array, volume.affine)
            notes = {}
        out.append(ImportedVolume(target, source, reader, volume.name))
        stamp = {**out[-1].stamp(), "path": target.name}
        if not record_source:
            del stamp["source"]
        text = json.dumps({**stamp, "options": asdict(options), **notes}, indent=2, default=str)
        # By rename, so that a reader never meets half a record.
        publish_text(directory / f"{name}.json", text + "\n")
        del volume  # before the next one is read
    return out


def unique_stems(paths: Sequence[Path]) -> dict[Path, str]:
    """A file-name stem per scan, with as many parent folders as it takes to tell them apart.

    ``study/7`` and ``other/7`` (two ParaVision experiments) become ``study_7`` and ``other_7``. The
    folder that holds them all, and those above it, are never part of a name.

    Raises:
        ValueError: two scans would still share a name.
    """
    resolved = list(dict.fromkeys(Path(p).resolve() for p in paths))
    above = len(Path(os.path.commonpath([p.parent for p in resolved])).parts)
    stems: dict[Path, str] = {}
    for depth in range(1, max(len(p.parts) for p in resolved) - above + 1):
        taken: dict[str, Path] = {}
        for p in resolved:
            folders = p.parts[above:-1][-(depth - 1) :] if depth > 1 else ()
            stems[p] = slug("_".join([*folders, p.name if p.is_dir() else p.stem or p.name]))
            taken.setdefault(stems[p], p)
        if len(taken) == len(resolved):
            return stems
    twin = next(p for p in resolved if taken[stems[p]] != p)
    raise ValueError(f"{taken[stems[twin]]} and {twin} would both be named {stems[twin]!r}")


__all__ = [
    "DICOM",
    "ImportOptions",
    "ImportedVolume",
    "import_scan",
    "is_kspace",
    "refuse_dicom",
    "scan_reader",
    "scans_in",
    "slug",
    "unique_stems",
    "volume_names",
]
