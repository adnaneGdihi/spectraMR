"""What the scan policies of ``training.multi_parameter.scan_agent`` cannot read of
``data.scanner_twin``. Their episodes hold one coil count, one square matrix and every contrast."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_coils import coil_counts_differ
from spectramr.config.schemas.data.scanner_twin_grid import is_rectangular

__all__ = ["refuse_for_scan_agent"]


def refuse_for_scan_agent(twin: Any) -> None:
    """Raise, by name, for the options of ``twin`` that a scan policy does not read."""
    if twin is None:
        return
    unread = {
        "scanners.*.n_coils": coil_counts_differ(twin),
        "scanners.*.session_drift": any(s.session_drift for s in twin.scanners.values()),
        "contrast_sets": twin.contrast_sets is not None,
        "matrix or fov_mm that is not square": is_rectangular(twin),
    }
    if found := [f"data.scanner_twin.{name}" for name, on in unread.items() if on]:
        raise ValueError(
            f"training.multi_parameter.scan_agent does not read {', '.join(found)}: its episodes "
            "hold one coil count, a square grid, every contrast and scans in no fixed order"
        )
