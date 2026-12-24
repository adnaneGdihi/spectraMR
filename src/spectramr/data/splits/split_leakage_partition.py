"""Leakage across every pair of a train/val/test partition."""

from __future__ import annotations

from typing import Any

from spectramr.data.splits.split_leakage_core import (
    SplitLeakageReport,
    SplitStatus,
    _overlap_report,
    _skipped,
)

__all__ = ["partition_leakage_report"]


def partition_leakage_report(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> SplitLeakageReport:
    """Subject/file overlap across every pair of a train/val/test partition.

    Subjects are keyed by ``record_split_key``, so repeat scans of one subject
    (``sub-X/ses-NN``) are caught across splits even when no ``subject_id`` is stamped.
    """
    pairs = [
        ("train", "validation", train, val),
        ("train", "held-out test", train, test),
        ("validation", "held-out test", val, test),
    ]
    last: SplitLeakageReport | None = None
    for left_name, right_name, left, right in pairs:
        if not left or not right:
            continue
        report = _overlap_report("paired_partition", left, right, sides=(left_name, right_name))
        if report.status == SplitStatus.LEAK:
            return report
        # An unverifiable pair outranks a later clean one.
        if last is None or last.status != SplitStatus.SKIPPED:
            last = report
    if last is None:
        return _skipped("paired_partition", "fewer than two non-empty splits to compare.")
    return last
