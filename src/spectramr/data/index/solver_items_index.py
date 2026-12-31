"""The ``solver_items`` index: a manifest v1 whose records each have their ``solver_items`` record."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from spectramr.data.index.manifest_v1 import read_v1, write_v1
from spectramr.data.index.solver_items_record import SolverItem, read_item

__all__ = ["ROUTE", "build_solver_items_index", "stated_items", "write_manifest"]

#: The ``data.dataset_type`` this index serves.
ROUTE = "solver_items"


def build_solver_items_index(index_path: str | Path | None) -> list[dict[str, Any]]:
    """The records of the manifest at ``data.source.index_path``, each with its ``solver_item``, the
    ``item_paths`` of its files by role and the ``item_values`` its record writes out."""
    knob = "data.source.index_path"
    if not index_path:
        raise ValueError(f"dataset_type {ROUTE!r} reads a manifest: set {knob}.")
    records = read_v1(index_path, knob=knob).records
    if not records:
        raise ValueError(f"{knob}={str(index_path)!r} lists no records; nothing to load.")
    for record in records:
        item, files, values = read_item(record["primary_path"])
        record |= {"solver_item": item, "item_paths": files, "item_values": values}
    return records


def stated_items(index_path: str | Path) -> Iterator[tuple[str, SolverItem]]:
    """``(manifest id, item)`` of every record, for a check that reads no array."""
    for record in build_solver_items_index(index_path):
        yield record["manifest_id"], record["solver_item"]


def write_manifest(root: Path, items: list[tuple[Path, str, str]], out: Path) -> Path:
    """The manifest v1 of ``(data file, subject id, contrast)`` items below ``root``."""
    rows = [
        {"path": str(path.relative_to(root)), "subject_id": subject, "contrast": contrast}
        for path, subject, contrast in items
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    return write_v1("manifest_from_files", root, "npy_slices", rows, out)
