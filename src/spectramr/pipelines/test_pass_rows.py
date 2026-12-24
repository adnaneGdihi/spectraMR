"""Per-case rows of a scored pass, split from :mod:`spectramr.pipelines.test_pass`."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from spectramr.core.seeding import SEED_STAMP_COLUMNS
from spectramr.infrastructure.reporting.metric_names import SPLIT_PREFIXES
from spectramr.infrastructure.training.validation_rows import IDENTIFIER_KEYS

#: Columns of ``validation_batches.csv`` that are not metrics.
_ROW_META = frozenset({"iteration", "epoch", "batch_index", "n_samples", *IDENTIFIER_KEYS, *SEED_STAMP_COLUMNS})


def _bare(metric: str) -> str:
    for prefix in SPLIT_PREFIXES:
        if metric.startswith(prefix):
            return metric[len(prefix) :]
    return metric


def case_id(row: dict[str, str]) -> str:
    """The row's identity: the loader's identifiers, so the same slice pairs across arms."""
    parts = [str(row.get(k, "")) for k in ("subject_id", "contrast", "file_id", "slice_index")]
    named = "/".join(p for p in parts if p)
    return named or f"batch{row.get('batch_index', '')}"


def final_eval_from_rows(rows_csv: Path) -> dict[str, dict[str, float]]:
    """``{metric: {case_id: value}}`` from a pass's per-batch rows; non-finite values are left out."""
    out: dict[str, dict[str, float]] = {}
    with rows_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            cid = case_id(row)
            for name, raw in row.items():
                if name in _ROW_META or raw in ("", None):
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    continue
                if math.isfinite(value):
                    out.setdefault(_bare(name), {})[cid] = value
    return out


__all__ = ["case_id", "final_eval_from_rows"]
