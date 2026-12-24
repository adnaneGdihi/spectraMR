"""Shards and manifest of the PMPS Stage-C synthetic paired corpus: the files' one owner.

Stage C writes each rendered pair ``(ulf, hf, theta)`` to
``<output_root>/<accepted|rejected>/shard_<k>/pair_<index>.<ext>`` and one ``manifest.json`` at
``<output_root>`` listing every pair with its gate verdict and residuals. Stage D's
``synthetic_paired_manifest`` names that manifest. Arrays are ``(C, H, W)`` float32.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.plane.writers.service import WRITER, VolumeLayout
from spectramr.shared.utils.safe_io import atomic_publish

logger = logging.getLogger(__name__)

__all__ = ["MANIFEST_NAME", "OUTPUT_FORMATS", "PAIR_KEYS", "write_manifest", "write_pair"]

OUTPUT_FORMATS: tuple[str, ...] = ("nifti", "h5", "npz")
PAIR_KEYS: tuple[str, ...] = ("ulf", "hf", "theta")
MANIFEST_NAME = "manifest.json"


# Container suffix per format; a NIfTI pair is one file per key.
_CONTAINERS: dict[str, str] = {"h5": ".h5", "npz": ".npz"}


def write_pair(
    root: Path,
    *,
    shard: int,
    index: int,
    accepted: bool,
    arrays: dict[str, np.ndarray],
    fmt: str,
) -> list[str]:
    """Write one pair and return its file paths relative to ``root``."""
    if fmt not in OUTPUT_FORMATS:
        raise ValueError(f"output_format {fmt!r} is not one of {OUTPUT_FORMATS}")
    missing = set(PAIR_KEYS) - set(arrays)
    if missing:
        raise ValueError(f"pair {index} lacks {sorted(missing)}")
    folder = root / ("accepted" if accepted else "rejected") / f"shard_{shard:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"pair_{index:06d}"
    data = {k: WRITER.cast(arrays[k], "float32") for k in PAIR_KEYS}
    if fmt in _CONTAINERS:
        paths = [folder / f"{stem}{_CONTAINERS[fmt]}"]
        WRITER.write_arrays(paths[0], data)
    else:
        paths = [folder / f"{stem}_{key}.nii.gz" for key in data]
        for path, value in zip(paths, data.values(), strict=True):
            WRITER.write_volume(path, value, np.eye(4), layout=VolumeLayout.CHANNEL_LAST)
    return [str(p.relative_to(root)) for p in paths]


def write_manifest(root: Path, records: list[dict[str, Any]], provenance: dict[str, Any]) -> Path:
    """Write the corpus manifest: every pair's record and the run's resolved knobs."""
    root.mkdir(parents=True, exist_ok=True)
    accepted = sum(1 for r in records if r["accepted"])
    payload = {
        "n_pairs": len(records),
        "n_accepted": accepted,
        "provenance": provenance,
        "pairs": records,
    }
    path = root / MANIFEST_NAME
    text = json.dumps(payload, indent=2, default=str)
    atomic_publish(path, lambda temp: Path(temp).write_text(text))
    logger.info("PMPS manifest: %d pairs (%d accepted) at %s", len(records), accepted, path)
    return path
