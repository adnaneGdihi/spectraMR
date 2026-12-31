"""What provenance says of the timing of a protocol. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.data.plane.datasets._scanner_twin_reception import acquired_support

__all__ = ["played"]


def played(
    scanner: Any, anatomy: str, protocol: str, slice_mm: float, seq: Any
) -> dict[str, float]:
    """The timing of ``protocol`` as ``seq``, its sequence at the matrix of the targets, plays it."""
    time = _scan_time(scanner, anatomy, protocol, slice_mm, seq)
    if scanner.reads_timeline(protocol):
        event = seq.timeline()[0]
        return {
            "te_ms": event.te_s * 1e3,
            "tr_ms": event.tr_s * 1e3,
            "b_s_per_mm2": event.b,
            **scanner.stamp(protocol),
            **time,
        }
    _, code = scanner.encoded(anatomy, protocol, slice_mm, scanner.config.matrix)
    return {
        **{k: getattr(code, k) for k in ("te_ms", "tr_ms", "ti_ms", "flip_deg", "echo_train")},
        "b_s_per_mm2": code.b_value,
        **time,
    }


def _scan_time(
    scanner: Any, anatomy: str, protocol: str, slice_mm: float, seq: Any
) -> dict[str, float]:
    """``averages``, and ``scan_time_s`` of all of them, fully sampled at the acquired matrix."""
    row, m = scanner.config.protocols[protocol], scanner.acquired(protocol)
    if row.closed_form and row.acquired_lines is not None:
        lines = acquired_support(pair(m)[0], row.acquired_lines).nonzero().flatten().tolist()
        seq = scanner.sequence(anatomy, protocol, slice_mm, lines)[1]
    elif row.file is None and m != scanner.config.matrix:
        if row.closed_form:
            seq = scanner.sequence(anatomy, protocol, slice_mm, list(range(pair(m)[0])))[1]
        else:
            seq = scanner.encoded(anatomy, protocol, slice_mm, m)[1].sequence
    return {"averages": row.averages, "scan_time_s": row.averages * float(seq.duration_s)}
