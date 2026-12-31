"""What the ``scanner_twin`` route refuses, and its item of the plane spec, from config alone."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.mixed import real_data_config
from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_kinds import item_refusal
from spectramr.data.normalization.kspace_scale import acs_band_rows
from spectramr.data.plane_spec.as_measured import as_measured_defects
from spectramr.data.plane_spec.scanner_twin_line_axis import line_axis_defects
from spectramr.data.plane_spec.scanner_twin_saturation import saturation_defects
from spectramr.data.plane_spec.scanner_twin_scale import (
    declares_scale,
    mixed_scale_defects,
    paired_scale_defects,
    scale_defects,
)
from spectramr.data.plane_spec.scanner_twin_velocity import velocity_defects
from spectramr.data.plane_spec.synthetic_options import synthetic_options
from spectramr.data.precision import PrecisionPlan

__all__ = ["ROUTE", "require_twin_served", "scanner_twin_defects", "scanner_twin_split"]

ROUTE = "scanner_twin"


def scanner_twin_defects(data: Any) -> list[tuple[str, str]]:
    """``(yaml key, message)`` for everything ``data`` declares that this route would not apply."""
    # The route reads no manifest, so the as-measured rule about a missing one does not hold.
    out = [d for d in as_measured_defects(data, ROUTE) if d[0] != "data.source.index_path"]
    if declares_scale(data):
        served = {"data.processing.enable_kspace_normalization"}
        if data.acquisition is None:  # what the plan then trips over; ``scale_defects`` names it
            served.add("data.processing.normalization_type")
        out = [d for d in out if d[0] not in served]
        out += (wrong := scale_defects(data))
        if data.mixed is not None and data.mixed.real is not None and not wrong:
            out += mixed_scale_defects(data, real_data_config(data))
        if data.scanner_twin.target_scan is not None:
            key = "data.processing.enable_kspace_normalization"
            out.append((key, f"data.scanner_twin.target_scan has its own scales: unset {key}."))
    if data.mixed is not None and data.mixed.real is not None:
        out += paired_scale_defects(data, real_data_config(data))
    out += line_axis_defects(data, declares_scale(data))
    if data.source.index_path:
        key = "data.source.index_path"
        out.append((key, f"{ROUTE} simulates its items and reads no manifest: unset {key}."))
    if data.domain.output.serves_kspace and data.scanner_twin.n_coils < 2:
        key = "data.scanner_twin.n_coils"
        message = f"{ROUTE} serves the k-space of at least two coils: raise {key}."
        out.append((key, message))
    if data.domain.output.serves_kspace:
        key = "data.domain.output"
        if message := item_refusal("kspace_output", [key], data.scanner_twin.item):
            out.append((key, message))
        if data.scanner_twin.target_scan is not None:
            message = f"data.scanner_twin.target_scan pairs two images: set {key}: image."
            out.append((key, message))
    if data.scanner_twin.scan_sum == "separable" and (why := _lines_differ(data.scanner_twin)):
        key = "data.scanner_twin.scan_sum"
        out.append((key, f"{key}: separable gives every line one signal, which {why} breaks."))
    if data.scanner_twin.play_sum == "tissues" and (why := _not_by_tissue(data.scanner_twin)):
        key = "data.scanner_twin.play_sum"
        out.append((key, f"{key}: tissues does not serve {why}: use cells."))
    out += _uncalibrated(data.scanner_twin)
    out += velocity_defects(data)
    out += saturation_defects(data)
    if data.precision.mode != "single":
        key = "data.precision.mode"
        out.append((key, f"{ROUTE} serves single precision: unset {key}."))
    return out


def _not_by_tissue(twin: Any) -> str | None:
    """What a play by tissue does not model, or that nothing is played."""
    played = twin.physiology is not None or any(not p.closed_form for p in twin.protocols.values())
    played |= any(s.played for s in twin.scanners.values())
    if twin.volume is not None:
        played = twin.volume.imaging == "engine"
    if not played:
        return "a config whose scans are all in closed form"
    for name, row in twin.scanners.items():
        errors = row.errors
        if row.concomitant:
            return f"scanners.{name}.concomitant"
        shading = max(row.b1_shading, ((row.draw and row.draw.b1_shading) or (0, 0))[1])
        if shading or "dielectric" in (row.coils.kind, row.coils.high_field_kind):
            return f"the B1 map of scanners.{name}, a value per cell"
        if errors is None:
            continue
        if errors.gradient_nonlinearity is not None:
            return f"scanners.{name}.errors.gradient_nonlinearity"
        if errors.slice_profile != "uniform" and (errors.eddy or any(errors.gradient_delay_us)):
            return f"scanners.{name}.errors.slice_profile with eddy or gradient_delay_us"
    return None


def _uncalibrated(twin: Any) -> list[tuple[str, str]]:
    """Presets whose coil maps are estimated from lines the input scan does not sample."""
    out = []
    for name, scanner in twin.scanners.items():
        band = acs_band_rows(pair(twin.matrix)[0], scanner.least_center_fraction, min_lines=0)
        lines, need = band.stop - band.start, scanner.coils.maps_acs_lines
        if scanner.coils.maps == "espirit" and lines < need:
            key = f"data.scanner_twin.scanners.{name}.center_fraction"
            out.append(
                (key, f"{key} samples {lines} calibration lines; coils.maps: espirit reads {need}.")
            )
    return out


def _lines_differ(twin: Any) -> str | None:
    """What gives the lines of a scan different signals, or plays the sequence instead."""
    causes = {
        f"item: {twin.item}": twin.item == "volume",
        "a protocol that is not a plain spin echo": any(
            not p.closed_form or p.b_value for p in twin.protocols.values()
        ),
        "a scanner error that needs the played sequence": any(
            s.played for s in twin.scanners.values()
        ),
        "a drift or scaled gradients of a scanner": any(
            (s.errors and s.errors.input_only) or s.session_drift for s in twin.scanners.values()
        ),
        "physiology": twin.physiology is not None,
        "blood_flow": twin.blood_flow is not None,
        "spin_physics": twin.spin_physics is not None,
    }
    return next((name for name, held in causes.items() if held), None)


def require_twin_served(data: Any) -> None:
    """Raise with every defect of ``data``."""
    if defects := scanner_twin_defects(data):
        raise ValueError(" | ".join(message for _, message in defects))


def scanner_twin_split(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    """A generated family: the spec's item is a slice of ``matrix``."""
    del validation
    require_twin_served(data)
    ny, nx = pair(data.scanner_twin.matrix)
    return "synthetic", synthetic_options((ny, nx, 1), precision)
