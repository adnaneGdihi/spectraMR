"""``data.scanner_twin.heart_function`` and ``physiology.rhythm``: how well the heart works and how it
beats. ``spectramr_io`` owns the ranges, the rhythms and what their options are unless given."""

from __future__ import annotations

import itertools
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_generators import choice_key

__all__ = [
    "REGULAR_RR_MS",
    "ScannerTwinHeartFunctionSchema",
    "ScannerTwinRhythmSchema",
    "check_heart",
    "heart_row",
    "spans",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_Span = float | tuple[float, float]
#: What an infarct does to the wall; a healthy heart does not read it.
_INFARCT = ("wall_motion", "scar_thickness", "border_deg")
#: The shortest and the longest regular beat, ms, unless ``physiology.rr_ms`` says otherwise.
REGULAR_RR_MS = (750.0, 1100.0)


class ScannerTwinHeartFunctionSchema(BaseModel):
    """``spectramr_io.heart_function.HeartFunction``. ``[low, high]`` is drawn per patient."""

    model_config = _FROZEN

    ejection_fraction: _Span | None = Field(
        None,
        description="Of the left ventricle, infarct included; unset: the healthy contraction. Values of "
        "0.75 and more with a strong beat leave a cavity of 5 to 8 mm radius.",
    )
    cavity: _Span = Field(1.0, description="Factor on the drawn size of the cavity.")
    wall: _Span = Field(1.0, description="Factor on the drawn thickness of the wall.")
    wall_motion: Literal["graded", "normal", "hypokinetic", "akinetic", "dyskinetic"] | float = (
        Field("graded", description="What an infarct leaves its territory; graded: by its depth.")
    )
    scar_thickness: float | None = Field(
        None, description="Thickness of a chronic scar over that of the wall; unset: the library's."
    )
    border_deg: float | None = Field(
        None, description="Angle over which the motion returns to normal; unset: the library's."
    )

    @model_validator(mode="after")
    def ordered(self) -> ScannerTwinHeartFunctionSchema:
        for name in ("ejection_fraction", "cavity", "wall"):
            v = getattr(self, name)
            if isinstance(v, tuple) and not v[0] < v[1]:
                raise ValueError(f"scanner_twin.heart_function.{name} needs low < high: {v}")
        return self


class ScannerTwinRhythmSchema(BaseModel):
    """``spectramr_io.rhythm_draws``: the rhythm around the drawn mean beat."""

    model_config = _FROZEN

    kind: Literal["variable", "ectopic", "atrial_fibrillation"] = Field(
        description="A regular heart leaves the block out."
    )
    options: dict[str, float] = Field(
        default_factory=dict,
        description="Of that kind in spectramr_io.rhythm_draws.RHYTHMS; unset: its values.",
    )


def heart_row(config: Any, patient_class: str) -> Any:
    """The ``heart_function`` row of ``patient_class``, whose key is it or a prefix of its path."""
    table = config.heart_function or {}
    key = choice_key(list(table), patient_class.split("+")[0])
    return None if key is None else table[key]


def spans(row: Any) -> dict[str, tuple[float, float]]:
    """The size factors of ``row`` as ranges."""
    given = {name: getattr(row, name) for name in ("cavity", "wall")}
    return {k: v if isinstance(v, tuple) else (v, v) for k, v in given.items()}


def _check_function(config: Any) -> None:
    where = "scanner_twin.heart_function"
    for key, row in config.heart_function.items():
        matched = [p for p in config.patients if choice_key([key], p.split("+")[0])]
        if key.split("/")[0] != "heart" or not matched:
            raise ValueError(f"{where}: {key!r} names no heart of patients {config.patients}")
        fields = type(row).model_fields
        healthy = all(p.split("/")[1] == "healthy" for p in matched)
        if healthy and (found := [n for n in _INFARCT if getattr(row, n) != fields[n].default]):
            raise ValueError(
                f"{where}.{key}: {found} are read by an infarct, and {matched} have none"
            )


def _ask_function(config: Any) -> None:
    """Let the library judge the corners of the ranges with a patient of each class."""
    from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row
    from spectramr.core.heart_twin import heart_function, library

    patients = library("patient_twin", ("PatientSpec", "render_patient"))
    grid = {"matrix": config.matrix, "fov_mm": config.fov_mm["heart"]}
    for name in config.patients:
        if (row := heart_row(config, name)) is None:
            continue
        anatomy, pathology, stage = class_row(name)
        for cavity, wall in itertools.product(*(sorted(set(v)) for v in spans(row).values())):
            try:
                spec = patients.PatientSpec(
                    anatomy, pathology, 0, stage=stage, heart=heart_function(row, cavity, wall)
                )
                patients.render_patient(spec, field_t=config.field_t, **grid)
            except ValueError as exc:
                raise ValueError(f"scanner_twin.heart_function ({name}): {exc}") from exc


def _check_rhythm(config: Any) -> None:
    from spectramr.core.heart_twin import library

    body, where = config.physiology, "scanner_twin.physiology"
    wrong = {n: getattr(body, n) for n in ("missed_triggers", "false_triggers")}
    if body.rhythm is None and not any(wrong.values()):
        return
    if not body.heartbeat:
        raise ValueError(f"{where}: rhythm and trigger errors need heartbeat: true")
    gated = any(p.ecg_gated for p in config.protocols.values())
    if any(wrong.values()) and not gated:
        raise ValueError(f"{where}: {wrong} are errors of a gate; no protocol is ecg_gated")
    if many := [n for n, p in config.protocols.items() if p.averages > 1]:
        raise ValueError(
            f"{where}: an irregular heart is not simulated over the averages of {many}"
        )
    if body.rhythm is None:
        return
    beat = library("patient_motion", ("Heartbeat",)).Heartbeat
    draws = library("rhythm_draws", ("draw_beats",))
    for rr in body.rr_ms:
        try:
            draws.draw_beats(beat(rr), body.rhythm.kind, 0, 60.0, **body.rhythm.options)
        except ValueError as exc:
            raise ValueError(f"{where}.rhythm: {exc}") from exc


def _check_gates(config: Any) -> None:
    shortest = REGULAR_RR_MS[0] if config.physiology is None else config.physiology.rr_ms[0]
    for name, p in config.protocols.items():
        if p.gate_ms is not None and not (p.ecg_gated and p.gate_ms < shortest):
            raise ValueError(
                f"scanner_twin.protocols.{name}.gate_ms {p.gate_ms:g} is the delay of an ecg_gated "
                f"scan, below the shortest beat of {shortest:g} ms"
            )


def check_heart(config: Any) -> None:
    """Refuse a function, a rhythm or a gate that nothing reads or the library does not draw."""
    if config.heart_function is not None:
        _check_function(config)
        _ask_function(config)
    if config.physiology is not None:
        _check_rhythm(config)
    _check_gates(config)
