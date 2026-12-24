"""The ISMRMRD index: the measured files under a data root."""

from __future__ import annotations

import fnmatch
from pathlib import Path

from spectramr.data.index.file_lookup import _SUFFIXES

__all__ = ["build_ismrmrd_index"]


def build_ismrmrd_index(data_root: str | Path, exclude_glob: str | None = None) -> list[str]:
    """List ISMRMRD files (``.mrd`` / ``.h5``) under ``data_root``, sorted.

    ``exclude_glob`` (e.g. ``"*nominal*"``) drops auxiliary files from the
    primary index so they are not reconstructed as standalone samples — they are
    instead resolved per-measured-file by :func:`resolve_nominal_file`.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"ISMRMRD data_root does not exist: {root}")
    return [
        str(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in _SUFFIXES
        and not (exclude_glob and fnmatch.fnmatch(p.name, exclude_glob))
    ]
