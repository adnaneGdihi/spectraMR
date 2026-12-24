"""Per-sample vendor ids from the manifest records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = ["vendor_ids_by_path"]


def vendor_ids_by_path(
    records: Sequence[Mapping[str, Any]],
    paths: Sequence[Path],
    vendor_map: Mapping[str, int],
    n_vendors: int,
) -> dict[str, int]:
    """``{path: vendor_id}`` for the record paths and their staged copies (same order)."""
    if len(records) != len(paths):
        raise ValueError(f"{len(records)} records but {len(paths)} paths")
    bad = {k: v for k, v in vendor_map.items() if not 0 <= int(v) < n_vendors}
    if bad:
        raise ValueError(f"vendor_map ids {bad} fall outside [0, n_vendors={n_vendors})")
    out: dict[str, int] = {}
    for record, path in zip(records, paths, strict=True):
        vendor = record.get("vendor")
        if vendor is None or vendor not in vendor_map:
            raise ValueError(
                f"record {record.get('primary_path', record)!r} has vendor {vendor!r}, "
                f"which data.multi_contrast.vendor_map {sorted(vendor_map)} does not name"
            )
        vid = int(vendor_map[vendor])
        out[str(record["primary_path"])] = vid
        out[str(path)] = vid
    return out
