"""What ``data.scanner_twin.phase_contrast.volume`` reads: velocity-encoded scans of a slab over the
heart phases ("4-D flow"). SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_vessels import check_slab_vessels

__all__ = ["check_flow_volume"]


def _unread(config: Any) -> dict[str, str]:
    """``{option in use: why the scan of a slab does not read it}``."""
    volume, out = config.phase_contrast.volume, {}
    slab = "phase_contrast.volume"
    if config.susceptibility_dephasing:
        out["susceptibility_dephasing"] = f"{slab} has no field spread within a partition"
    for name, scanner in config.scanners.items():
        if scanner.line_pattern != "random":
            out[f"scanners.{name}.line_pattern"] = f"{slab} draws a Poisson disk over ky-kz"
        if scanner.errors is not None and scanner.errors.slice_profile != "uniform":
            out[f"scanners.{name}.errors.slice_profile"] = "the library refuses it with flow"
    for name, row in config.protocols.items():
        default = type(row).model_fields["min_amplitude"].default
        if volume.imaging == "closed_form" and row.min_amplitude != default:
            out[f"protocols.{name}.min_amplitude"] = f"{slab}.imaging: engine reads it"
    jet = config.phase_contrast.jet
    if jet is not None and jet.peak_cm_s is not None:
        out["phase_contrast.jet.peak_cm_s"] = "the volume flow sets the speed of a stenosis"
    return out


def _check_views(row: Any, where: str) -> None:
    """A scan of real beats sorts one pattern of lines into the heart phases of a slab."""
    if row.views is None:
        return
    needed = {
        "volume": row.volume is not None,
        "heart_phases above 1": row.heart_phases > 1,
        "line_sampling: same": row.line_sampling == "same",
    }
    if missing := [name for name, there in needed.items() if not there]:
        raise ValueError(f"{where}.views needs {', '.join(missing)}")


def check_flow_volume(config: Any) -> None:
    """Refuse by name what a velocity-encoded scan of a slab does not read."""
    row, where = config.phase_contrast, "scanner_twin.phase_contrast"
    if row is None:
        return
    _check_views(row, where)
    if row.volume is None:
        return
    if unread := _unread(config):
        why = "; ".join(f"scanner_twin.{name}: {reason}" for name, reason in unread.items())
        raise ValueError(f"{where}.volume: {why}")
    anatomies = sorted({p.split("/")[0] for p in config.patients})
    if row.csf is None and row.flow_field is None:  # else none of its vessels flows
        check_slab_vessels(config, row, row.volume, anatomies, where)
    if row.volume.readout_stride > (positions := pair(config.matrix)[1]):
        raise ValueError(
            f"{where}.volume.readout_stride: {row.volume.readout_stride} is above the {positions} "
            "readout positions of scanner_twin.matrix, so some steps would take none"
        )
