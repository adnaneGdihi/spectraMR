"""Case loading and cross-arm alignment for the comparison mosaics.

Split out of :mod:`spectramr.infrastructure.reporting.comparison.arms`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..cases.loader import load_image_pair_cases, load_report_cases

__all__ = ["align_cases"]


def _target_key(case: dict) -> str:
    """Content key for a case: its acceleration and its reference slice.

    Insensitive to float round-off and scale; the acceleration is part of the
    key because one reference slice is reconstructed once per R.
    """
    arr = np.asarray(case["target"], dtype=np.float64)
    peak = float(np.abs(arr).max()) or 1.0
    digest = hashlib.sha1(np.round(arr / peak, 3).tobytes(), usedforsecurity=False).hexdigest()
    return f"{case.get('acceleration')}|{digest}"


def _image_cases(run: Path, step: int | None, prefer_png: bool) -> list[dict]:
    if prefer_png:
        cases = load_image_pair_cases(run, step=step)
        if cases:
            return cases
    payload = load_report_cases(run, task="reconstruction", step=step)
    return list(payload.get("cases_kspace", []))


def align_cases(cases: dict[str, list[dict]], max_rows: int) -> list[str]:
    """Case keys present in every arm, at most ``max_rows``, spread across accelerations.

    Taken round-robin over R so a four-row mosaic of a three-R cascade shows
    every R rather than four slices of the lowest one.
    """
    keyed = {label: {_target_key(c): c for c in cs} for label, cs in cases.items()}
    if not keyed or any(not v for v in keyed.values()):
        return []
    first = next(iter(keyed.values()))
    common = [k for k in first if all(k in v for v in keyed.values())]
    by_r: dict[str, list[str]] = {}
    for key in common:
        by_r.setdefault(key.split("|", 1)[0], []).append(key)
    picked: list[str] = []
    while len(picked) < max_rows and any(by_r.values()):
        for keys in by_r.values():
            if keys and len(picked) < max_rows:
                picked.append(keys.pop(0))
    return picked
