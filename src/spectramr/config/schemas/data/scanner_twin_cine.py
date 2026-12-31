"""``data.scanner_twin.cine``: a cine of a beating heart, ``spectramr_io.cine.acquire_cine``."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_heart import (
    ScannerTwinHeartFunctionSchema,
    heart_row,
    spans,
)
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_physiology import filling_of

__all__ = ["ScannerTwinCineSchema", "check_cine"]

_FAMILIES = ("balanced_ssfp", "gradient_echo")
#: The shortest time between two detected waves that a drawn irregular rhythm or a false trigger is
#: planned for, ms.
_SHORT_INTERVAL_MS = 100.0
#: Below this field, T, ``spectramr_io`` refuses a balanced steady cine with concomitant fields and B0 across
#: the bore.
_LOW_FIELD_T = 0.5
#: The same with B0 along the bore for a slice further than this from the isocentre, mm.
_NEAR_MM = 20.0


class ScannerTwinCineSchema(BaseModel):
    """One item is one patient's cine."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    mode: Literal["real_time", "prospective", "retrospective"] = Field(
        "real_time",
        description="real_time: frame after frame, each every acceleration-th line. prospective: "
        "views lines of each frame after each R wave. retrospective: sorted by the beat afterwards.",
    )
    frames: int = Field(16, ge=2, le=64, description="Of the cine.")
    views: int = Field(8, ge=1, le=64, description="Lines a gated cine reads per frame and beat.")
    target: Literal["frames", "labels"] = Field(
        "frames",
        description="frames: the noise-free image of every frame. labels: its class map, "
        "0 background, 1 cavity, 2 wall, 3 infarct of the wall, 4 infarct of papillary muscle, "
        "which lies in the cavity (core.heart_twin.CLASSES).",
    )
    serve: Literal["all", "ed_es"] = Field(
        "all", description="ed_es: the end-diastolic and then the end-systolic frame."
    )
    slices: int = Field(
        1, ge=1, le=16, description="Short-axis slices, centred on the ventricle; serve: ed_es."
    )
    slice_gap_mm: float = Field(0.0, ge=0, le=20, description="Between two slices.")
    start_up: bool = Field(
        False,
        description="real_time: begin right after the dummies of the protocol instead of in the "
        "steady state.",
    )
    method: Literal["steady", "stepped"] = Field(
        "steady",
        description="steady: each line as if repeated for ever. stepped: the lines of a balanced "
        "protocol in the order of the scan, which eddy currents and low fields with B0 across the bore "
        "need; about 5 times slower per item.",
    )
    inflow: bool = Field(
        False,
        description="Blood that enters the slice is fresh and brighter, in the input and the target, as the "
        "volume of the ventricles moves it; one speed over each section. Needs heart_function.",
    )
    wall_history: bool = Field(
        False,
        description="Muscle that the shortening of the ventricle moves through the slice is brighter, in the "
        "input and the target. It overshoots real scans. Needs heart_function.",
        json_schema_extra=LATE,
    )


def _window_fits(config: Any, p: Any, where: str) -> None:
    row, shortest = config.cine, config.physiology.rr_ms[0]
    window = (p.gate_ms or 0.0) + row.frames * row.views * p.tr_ms
    if window > shortest:
        raise ValueError(
            f"{where}: {row.frames} frames of {row.views} views end {window:.0f} ms after the R "
            f"wave, past the shortest beat of {shortest:g} ms"
        )


def _views_fit(config: Any, p: Any, where: str) -> None:
    steady = config.physiology.rhythm is None and not config.physiology.false_triggers
    limit = config.physiology.rr_ms[0] if steady else _SHORT_INTERVAL_MS
    if (span := config.cine.views * p.tr_ms) > limit:
        raise ValueError(
            f"{where}: {config.cine.views} views take {span:.0f} ms; the shortest beat "
            f"planned for is {limit:g} ms"
        )


#: What the views of a gated mode must fit into; a mode not named here has no gate.
_GATED_FIT = {"prospective": _window_fits, "retrospective": _views_fit}


def _protocols(config: Any) -> None:
    mode = config.cine.mode
    for name in dict.fromkeys(config.protocol_of["heart"]):
        p, where = config.protocols[name], f"scanner_twin.protocols.{name}"
        if p.family not in _FAMILIES:
            raise ValueError(f"{where}: item: cine plays {_FAMILIES}, not {p.family}")
        if p.ecg_gated != (mode in _GATED_FIT):
            raise ValueError(f"{where}.ecg_gated must be {not p.ecg_gated} for cine.mode {mode}")
        if p.shots_per_beat != 1:
            raise ValueError(f"{where}.shots_per_beat: a cine sets them by cine.views and frames")
        if p.gate_ms is not None and mode != "prospective":
            raise ValueError(f"{where}.gate_ms is read by cine.mode: prospective")
        if mode in _GATED_FIT:
            _GATED_FIT[mode](config, p, where)


def _remembered(config: Any, scanner: Any, half_mm: float) -> str | None:
    """The key of what a line of a balanced cine, whose slices lie up to ``half_mm`` from their centre,
    keeps from the lines before it."""
    if scanner.errors is not None and any(amplitude for amplitude, _ in scanner.errors.eddy):
        return "errors.eddy"
    if not scanner.concomitant or (scanner.field_t or config.field_t) >= _LOW_FIELD_T:
        return None
    if scanner.b0_axis != "z":
        return "concomitant (B0 across the bore, below 0.5 T)"
    if (far := abs(scanner.offset_mm) + half_mm) > _NEAR_MM:
        return f"concomitant (below 0.5 T, a slice {far:g} mm from the isocentre)"
    return None


def _line_order(config: Any, half_mm: float = 0.0) -> None:
    """Refuse ``method: steady`` where the lines remember those before them."""
    protocols = [n for n in config.protocol_of["heart"]
                 if config.protocols[n].family == "balanced_ssfp"]  # fmt: skip
    if config.cine.method != "steady" or not protocols:
        return
    for name, s in config.scanners.items():
        if found := _remembered(config, s, half_mm):
            raise ValueError(
                f"scanner_twin.scanners.{name}.{found}: the lines of a balanced cine ({protocols}) "
                "remember it from the lines before, which change with every jump of the line order; set "
                "scanner_twin.cine.method: stepped"
            )


def _scanners(config: Any) -> None:
    row = config.cine
    families = {n: config.protocols[n].family for n in config.protocol_of["heart"]}
    balanced = [n for n, family in families.items() if family == "balanced_ssfp"]
    if row.method == "stepped" and len(balanced) < len(families):
        raise ValueError(
            "scanner_twin.cine.method: stepped plays balanced_ssfp protocols only; a gradient_echo cine "
            "has every error of the scanner with method: steady"
        )
    for name, s in config.scanners.items():
        where = f"scanner_twin.scanners.{name}"
        if row.mode == "real_time" and not float(s.acceleration).is_integer():
            raise ValueError(f"{where}.acceleration {s.acceleration}: a cine reads a whole comb")
        if row.mode != "real_time" and s.acceleration != 1:
            raise ValueError(f"{where}.acceleration: a {row.mode} cine reads every line, so 1")
        if s.center_fraction != type(s).model_fields["center_fraction"].default:
            raise ValueError(f"{where}: a cine does not read ['center_fraction']")
        errors = s.errors
        if errors is not None and errors.motion is not None:
            raise ValueError(f"{where}.errors.motion is the pose of one frame; a cine refuses it")
        bent = s.concomitant or (
            errors is not None and (errors.eddy or errors.gradient_nonlinearity is not None)
        )
        if row.start_up and bent:
            raise ValueError(
                f"{where}: cine.start_up is not simulated with concomitant fields, eddy currents or "
                "nonlinear gradients"
            )


def _instants(config: Any) -> None:
    """Refuse ``serve: ed_es`` where the drawn beats can leave no frame at one of the two."""
    from spectramr.core.heart_twin import instants, library

    row, body = config.cine, config.physiology
    if body.rhythm is not None or body.missed_triggers or body.false_triggers:
        raise ValueError(
            "scanner_twin.cine.serve: ed_es needs a regular heart whose gate sees every beat: the "
            "label is that of a regular beat"
        )
    motion = library("patient_motion", ("Physiology", "contraction"))
    rounded = motion.Physiology(levels=body.levels).rounded
    full = {}
    if filling_of(config) == "one_wave":
        full = {"filling": library("heart_filling", ("Filling",)).Filling(0.25, 0.0)}
    middle = (np.arange(row.frames) + 0.5) / row.frames
    for name in config.protocol_of["heart"]:
        p = config.protocols[name]
        for rr in np.arange(body.rr_ms[0], body.rr_ms[1] + 1, 5.0):
            share = middle
            if row.mode == "prospective":
                share = ((p.gate_ms or 0.0) + middle * row.frames * row.views * p.tr_ms) / rr
            if instants(rounded(motion.contraction(share, **full))) is None:
                raise ValueError(
                    f"scanner_twin.cine.serve: ed_es: no frame of protocols.{name} is at end-diastole "
                    f"or at end-systole in a beat of {rr:g} ms; change frames, views, gate_ms or "
                    "physiology.levels"
                )


def _stack(config: Any) -> None:
    """A stack reaches both ends of the longest ventricle, so that its volume is that of the label."""
    from spectramr.core.heart_twin import heart_function, library

    row = config.cine
    if row.slices == 1:
        if row.slice_gap_mm:
            raise ValueError("scanner_twin.cine.slice_gap_mm is read with slices above 1")
        return
    if row.serve != "ed_es" or row.target != "labels":
        raise ValueError("scanner_twin.cine.slices above 1 needs serve: ed_es and target: labels")
    patients = library("patient_twin", ("PatientSpec", "render_patient"))
    grid = {"matrix": config.matrix, "fov_mm": config.fov_mm["heart"]}
    for name in config.patients:
        size = spans(heart_row(config, name))["cavity"][1]
        spec = patients.PatientSpec("heart", "healthy", 0, heart=heart_function(
            ScannerTwinHeartFunctionSchema(), size, 1.0))  # fmt: skip
        maps = patients.render_patient(spec, field_t=config.field_t, **grid)
        need = 2 * max(maps.record["heart"]["rest"]["half_lengths_mm"])
        have = row.slices * (maps.slice_mm + row.slice_gap_mm)
        if have < need:
            raise ValueError(
                f"scanner_twin.cine: {row.slices} slices cover {have:g} mm of a ventricle of up to "
                f"{need:g} mm ({name}); raise slices or slice_gap_mm"
            )
        _line_order(config, (row.slices - 1) / 2 * (maps.slice_mm + row.slice_gap_mm))


def _followed(config: Any, bare: list[str], name: str, stuff: str) -> None:
    """Refuse the option ``name`` where the library cannot follow the ``stuff`` it moves."""
    where = f"scanner_twin.cine.{name}"
    if bare:
        raise ValueError(
            f"{where}: the volume of the ventricles moves the {stuff}; scanner_twin.heart_function has "
            f"no row for {bare}"
        )
    if config.cine.start_up:
        raise ValueError(f"{where} is that of a scan that has run for long; leave start_up out")


def check_cine(config: Any) -> None:
    """Refuse what a cine does not simulate or serve."""
    if (row := config.cine) is None:
        return
    if other := [p for p in config.patients if p.split("/")[0] != "heart"]:
        raise ValueError(f"scanner_twin.item: cine scans hearts, not {other}")
    if config.play_sum == "tissues":
        raise ValueError("scanner_twin.play_sum: tissues is not read by item: cine")
    if config.physiology is None or not config.physiology.heartbeat:
        raise ValueError("scanner_twin.item: cine needs scanner_twin.physiology with a heartbeat")
    bare = [p for p in config.patients if heart_row(config, p) is None]
    if bare and (config.heart_function or row.target == "labels"):
        raise ValueError(
            f"scanner_twin.heart_function has no row for {bare}, whose truth is served"
        )
    for name, stuff in (("inflow", "blood"), ("wall_history", "muscle")):
        if getattr(row, name):
            _followed(config, bare, name, stuff)
    if row.start_up and row.mode != "real_time":
        raise ValueError("scanner_twin.cine.start_up is read by mode: real_time")
    if row.start_up and row.method == "stepped":
        raise ValueError("scanner_twin.cine.start_up is read by method: steady")
    if row.mode == "real_time" and row.views != type(row).model_fields["views"].default:
        raise ValueError("scanner_twin.cine.views is read by the gated modes")
    if row.serve == "ed_es" and row.mode == "real_time":
        raise ValueError("scanner_twin.cine.serve: ed_es needs a gated mode")
    _protocols(config)
    _scanners(config)
    _line_order(config)
    if row.serve == "ed_es":
        _instants(config)
    _stack(config)
