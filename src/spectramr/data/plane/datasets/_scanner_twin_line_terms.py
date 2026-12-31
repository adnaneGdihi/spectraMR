"""``errors.line_terms`` of a scanner as fields of the library's ``ScannerErrors``. All data is
SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.data.plane.datasets._scanner_twin_library import part

__all__ = ["line_terms", "sized_terms"]

_KEY = "scanners.*.errors.line_terms"


def _drift(row: Any, field_t: float) -> Any:
    """The library's ``FieldDrift`` of either way to declare one, or None."""
    if (drift := row.field_drift) is not None:
        terms = part(_KEY, "scanner_line_terms", ("FieldDrift",))
        return terms.FieldDrift(drift.hz_per_s, tuple(drift.settling))
    if (warm := row.warming) is not None:
        magnet = part(_KEY, "halbach_magnet", ("temperature_drift",))
        return magnet.temperature_drift(
            field_t, c_per_s=warm.c_per_s, settling_c=warm.settling_c, ppm_per_c=warm.ppm_per_c
        )
    return None


def line_terms(row: Any, field_t: float) -> dict[str, Any]:
    """What the block ``row`` sets of ``ScannerErrors``; empty without one."""
    if row is None:
        return {}
    return {
        "eddy_cross": tuple(row.eddy_cross),
        "eddy_b0": tuple(row.eddy_b0),
        "field_drift": _drift(row, field_t),
    }


def sized_terms(row: Any, eddy: float) -> Any:
    """``row`` with its eddy currents times ``eddy``. A drift is the magnet's own and keeps its size."""
    if row is None:
        return None
    cross = [(a, b, size * eddy, tau) for a, b, size, tau in row.eddy_cross] if eddy else []
    common = [(axis, mm * eddy, tau) for axis, mm, tau in row.eddy_b0] if eddy else []
    return row.model_copy(update={"eddy_cross": cross, "eddy_b0": common})
