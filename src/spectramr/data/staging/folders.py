"""Staging sources that may be folders of DICOM slices: a folder's files are copied side by side.

Loose files and folders go through one staging call, so room, lease and eviction see one set. A
folder's copy is ``<stage>/<folder>/@<digest of its files>/``, as :func:`api.stage_tree` lays one out.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from spectramr.data.readers.dicom_volumes import dicom_files
from spectramr.data.readers.parallel_headers import map_headers

from .api import _stage
from .layout import dest_path, file_key, tree_path

__all__ = ["files_of", "stage_sources"]


def files_of(sources: Iterable[Path | str]) -> dict[Path, list[Path]]:
    """Each distinct source and the files a read of it opens: itself, or those in a folder."""
    unique = sorted({Path(s) for s in sources})
    held = iter(map_headers(dicom_files, folders := [s for s in unique if s.is_dir()]))
    inside = dict(zip(folders, held, strict=True))
    if empty := [str(f) for f, files in inside.items() if not files]:
        raise FileNotFoundError(f"data.staging: {empty[0]} holds no file")
    return {s: inside.get(s, [s]) for s in unique}


def stage_sources(cfg: Any, sources: Iterable[Path | str]) -> dict[Path, Path]:
    """``{source: copy}`` under ``cfg.root``; a source that stays in place maps to itself.

    Raises:
        FileNotFoundError: a source does not exist, or is an empty folder.
        StagingNoSpaceError: the set does not fit and ``when_full`` is ``raise``.
    """
    held = files_of(sources)
    files = sorted({f for members in held.values() for f in members})
    stats = dict(zip(files, map_headers(os.stat, files), strict=True))
    rel: dict[Path, Path] = {}  # a folder's file -> its place under the stage
    for source, members in held.items():
        if members != [source]:
            home = tree_path(source, [(f.name, stats[f]) for f in members])
            rel.update({f: home / f.name for f in members})

    def dest_of(stage: Path, source: Path) -> Path:
        inside = rel.get(source)
        return stage / inside if inside else dest_path(stage, source, file_key(stats[source]))

    copies, _ = _stage(cfg, files, stats, dest_of)
    return {
        s: copies[s] if members == [s] else copies[members[0]].parent for s, members in held.items()
    }
