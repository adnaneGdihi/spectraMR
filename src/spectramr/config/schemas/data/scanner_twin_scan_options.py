"""Which kinds of item read the options of the magnet, the receiver, the pulses and the sequences: part of
``ITEM_OPTIONS``."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_families import FAMILY_ROWS
from spectramr.config.schemas.data.scanner_twin_option_rows import (
    ANY,
    PLAYED,
    OptionRow,
    field,
    option,
    rows,
)

__all__ = ["SCAN_OPTIONS"]

#: The kinds whose scans are the library's scan, play, play_volume or scan_volume.
_SCANNED = "scan session stack volume tracer"


def _terms(scanner: Any) -> Any:
    return scanner.errors and scanner.errors.line_terms


SCAN_OPTIONS: dict[str, OptionRow] = {
    # The neighbours of a stack and the slab of a velocity scan take the field of the central slice.
    "magnet": option(
        "scan session course volume",
        rows("scanners", "magnet", lambda s: s.magnet is not None),
    ),
    "prescan": option(
        "scan session course volume",
        rows("scanners", "prescan", lambda s: s.prescan is not None),
    ),
    "further_family": option(ANY, rows("protocols", "family", lambda p: p.family in FAMILY_ROWS)),
    "scan_record": option("scan session stack", field("scan_record")),
    "sequence": option(ANY, rows("protocols", "sequence", lambda p: bool(p.sequence))),
    "image": option(ANY, rows("protocols", "image", lambda p: p.image > 0)),
    "fat_spectrum": option(ANY, field("fat_spectrum")),
    "geometry_check": option(PLAYED, field("geometry_check")),
    # The other kinds play pulses or directions that the sequence of the protocol does not hold.
    "sequence_limits": option(f"{ANY} cine", field("sequence_limits")),
    "pulses": option(ANY, rows("protocols", "pulses", lambda p: p.pulses is not None)),
    "line_terms": option(
        "volume",
        rows("scanners", "errors.line_terms", lambda s: bool(_terms(s)) and _terms(s).eddy),
    ),
    "field_drift": option(
        "scan session stack volume",
        rows("scanners", "errors.line_terms", lambda s: bool(_terms(s)) and _terms(s).drifts),
    ),
    # The library's scans of velocity, blood, saturation and other nuclei have none of these.
    "gradient_scale_error": option(
        _SCANNED,
        rows(
            "scanners",
            "errors.gradient_scale_error",
            lambda s: s.errors is not None and any(s.errors.gradient_scale_error),
        ),
    ),
    "receive": option(_SCANNED, rows("scanners", "receive", lambda s: s.receive is not None)),
    "session_drift": option(
        "session stack", rows("scanners", "session_drift", lambda s: s.session_drift is not None)
    ),
    "coil_coupling": option(
        ANY,
        rows("scanners", "coils.coil_coupling", lambda s: s.coils.coil_coupling is not None),
    ),
}
