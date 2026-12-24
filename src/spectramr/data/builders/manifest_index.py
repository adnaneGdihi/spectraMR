"""A self-indexed loader's native index from a manifest v1 (``data.source.index_path``).

``bart_kspace``, ``ismrmrd_kspace`` and ``oracle_bssfp`` build their index from the manifest's
records when ``data.source.index_path`` names one, instead of globbing ``data_root``. The
manifest is read by ``spectramr_io`` (:func:`~spectramr.data.index.manifest_v1.read_v1`); this
module only shapes the records into each loader's index. Per-file existence is enforced by the
dataset's reader.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from spectramr.data.index.manifest_v1 import ManifestRead, read_v1

__all__ = ["build_index_from_manifest"]

_KNOB = "data.source.index_path"


def _paths(read: ManifestRead, *, file_pattern: str | None = None, **_: Any) -> list[str]:
    recs = read.records
    if file_pattern:
        recs = [r for r in recs if file_pattern in Path(r["primary_path"]).stem]
    return [r["primary_path"] for r in recs]


def _oracle(read: ManifestRead, *, oracle_b0_map: str | None = None, **_: Any) -> list[dict]:
    if not oracle_b0_map:
        raise ValueError(
            "oracle_bssfp manifest index requires the shared b0_map from "
            "data.oracle_bssfp.b0_map (the phase-cycled stack records pair "
            "with one B0 reference under the manifest's data root)."
        )
    b0 = str(read.root / oracle_b0_map)
    return [{"stack": r["primary_path"], "b0_map": b0} for r in read.records]


#: Loader file type -> the shape its index takes (flat paths, or oracle stack/B0 pairs).
_SHAPES: dict[str, Callable[..., list[Any]]] = {
    "bart": _paths,
    "ismrmrd": _paths,
    "twix": _paths,
    "oracle_bssfp": _oracle,
}


def build_index_from_manifest(
    index_path: str | Path,
    file_type: str,
    *,
    oracle_b0_map: str | None = None,
    file_pattern: str | None = None,
) -> list[Any]:
    """The loader's native index from the v1 manifest at ``index_path``.

    ``file_pattern`` keeps the bart/ismrmrd/twix records whose file stem contains it.

    Raises:
        ValueError: an unsupported ``file_type``, an empty manifest, or an oracle index without
            its ``b0_map``; ``ManifestRefusedError`` for a missing, pickled or non-v1 manifest.
    """
    shape = _SHAPES.get(file_type)
    if shape is None:
        raise ValueError(
            f"build_index_from_manifest: unsupported file_type {file_type!r} "
            f"(supported: {', '.join(sorted(_SHAPES))})."
        )
    read = read_v1(index_path, knob=_KNOB)
    if not read.records:
        raise ValueError(f"{_KNOB}={str(index_path)!r} lists no records; nothing to load.")
    return shape(read, oracle_b0_map=oracle_b0_map, file_pattern=file_pattern)
