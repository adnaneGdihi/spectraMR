"""``data.scanner_twin``: what a run draws per item from a range, so that it sees many scanners,
timings, coils and patients. A declared value beside a range is its nominal and lies in it."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_draw_patient import check_patients_draw
from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = [
    "CoilVarySchema", "FieldDrawSchema", "ProtocolDrawSchema",
    "ScannerDrawSchema", "check_draws", "check_protocol_draw",
    "check_scanner_draw", "drawn_extremes", "drawn_timings", "drawn_values", "timing_role", "within",
]  # fmt: skip

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
Range = tuple[float, float]
_PREFIX = "scanner_twin"


def _ordered(model: BaseModel, key: str, low: float) -> None:
    """Every range of ``model`` needs ``low <= a < b``."""
    for name in type(model).model_fields:
        value = getattr(model, name)
        if isinstance(value, tuple) and not (low <= value[0] < value[1]):
            raise ValueError(f"{key}.{name} needs {low:g} <= low < high, got {value}")


class FieldDrawSchema(BaseModel):
    """Field strength, uniform in the field or in its logarithm."""

    model_config = _FROZEN

    low: float = Field(gt=0, description="Lowest field, T.")
    high: float = Field(gt=0, description="Highest field, T.")
    scale: Literal["linear", "log"] = Field("linear", description="log: uniform in log B0.")

    @model_validator(mode="after")
    def ordered(self) -> FieldDrawSchema:
        if not self.low < self.high:
            raise ValueError(
                f"{_PREFIX}.scanners.*.draw.field_t needs low < high, got {self.low}, {self.high}"
            )
        return self


class ScannerDrawSchema(BaseModel):
    """``scanners.<name>.draw``: ranges of one preset, drawn uniformly per item."""

    model_config = _FROZEN

    field_t: FieldDrawSchema | None = None
    snr0_factor: Range | None = Field(None, description="Factor on snr0.")
    acceleration: Range | None = None
    center_fraction: Range | None = None
    b0_hz_max: Range | None = None
    b0_harmonics_factor: Range | None = Field(None, description="Factor on b0_harmonics.")
    b1_shading: Range | None = None
    offset_mm: Range | None = None
    line_pattern: list[Literal["random", "equispaced"]] | None = Field(None, min_length=2)
    digitiser_bits: list[int] | None = Field(None, min_length=2)
    coil_q: Range | None = Field(
        None, description="receive.band.coil_q.", json_schema_extra=LATE)
    interference_factor: Range | None = Field(
        None, description="Factor on the strengths of receive.interference.", json_schema_extra=LATE)
    interference_shift_hz: Range | None = Field(
        None, description="Added to the frequency of every tone.", json_schema_extra=LATE)
    echo_shift_factor: Range | None = Field(
        None, description="Factor on receive.echo.shift.", json_schema_extra=LATE)
    gradient_scale_factor: Range | None = Field(
        None, description="Factor on errors.gradient_scale_error.", json_schema_extra=LATE)

    @model_validator(mode="after")
    def validate_ranges(self) -> ScannerDrawSchema:
        key = f"{_PREFIX}.scanners.*.draw"
        if all(getattr(self, n) is None for n in type(self).model_fields):
            raise ValueError(f"{key} draws nothing: give a range or leave the block out")
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, tuple) and not value[0] < value[1]:
                raise ValueError(f"{key}.{name} needs low < high, got {value}")
        floors = {"acceleration": 1.0, "snr0_factor": 1e-9, "b0_harmonics_factor": 0.0,
                  "center_fraction": 0.0, "b0_hz_max": 0.0, "b1_shading": 0.0,
                  "coil_q": 1e-9, "interference_factor": 0.0}  # fmt: skip
        for name, floor in floors.items():
            if (value := getattr(self, name)) is not None and value[0] < floor:
                raise ValueError(f"{key}.{name} must be at least {floor:g}, got {value}")
        for name, top in (("center_fraction", 1.0), ("b1_shading", 0.499)):
            if (value := getattr(self, name)) is not None and value[1] > top:
                raise ValueError(f"{key}.{name} is at most {top:g}, got {value}")
        for name in ("line_pattern", "digitiser_bits"):
            value = getattr(self, name)
            if value is not None and len(set(value)) != len(value):
                raise ValueError(f"{key}.{name} repeats a choice: {value}")
        if self.digitiser_bits is not None and not all(2 <= b <= 24 for b in self.digitiser_bits):
            raise ValueError(f"{key}.digitiser_bits must be in 2..24: {self.digitiser_bits}")
        return self


class CoilVarySchema(BaseModel):
    """What a redraw changes of wire loops; a seed changes nothing about them."""

    model_config = _FROZEN

    turn_deg: Range | None = Field(None, description="Turn of the ring about z.")
    shift_mm: float | None = Field(
        None, gt=0, description="Largest shift of the array along each of x, y and z."
    )
    radius_mm: Range | None = None
    loop_radius_mm: Range | None = None
    length_mm: Range | None = None

    @model_validator(mode="after")
    def some(self) -> CoilVarySchema:
        key = f"{_PREFIX}.scanners.*.coils.vary"
        if all(getattr(self, n) is None for n in type(self).model_fields):
            raise ValueError(f"{key} changes nothing: give a range")
        for name in ("turn_deg", "radius_mm", "loop_radius_mm", "length_mm"):
            value = getattr(self, name)
            floor = -360.0 if name == "turn_deg" else 1e-6
            if value is not None and not floor <= value[0] < value[1]:
                raise ValueError(f"{key}.{name} needs {floor:g} <= low < high, got {value}")
        return self


class ProtocolDrawSchema(BaseModel):
    """``protocols.<name>.draw``: ranges of the sequence timing, drawn uniformly per item."""

    model_config = _FROZEN

    tr_ms: Range | None = None
    te_ms: Range | None = None
    ti_ms: Range | None = None
    flip_deg: Range | None = None
    b_value: Range | None = None
    echo_spacing_ms: Range | None = None
    averages: tuple[int, int] | None = None

    @model_validator(mode="after")
    def validate_ranges(self) -> ProtocolDrawSchema:
        key = f"{_PREFIX}.protocols.*.draw"
        if all(getattr(self, n) is None for n in type(self).model_fields):
            raise ValueError(f"{key} draws nothing: give a range or leave the block out")
        _ordered(self, key, 1e-6)
        if self.flip_deg and self.flip_deg[1] > 180:
            raise ValueError(f"{key}.flip_deg is at most 180: {self.flip_deg}")
        if self.averages and not 1 <= self.averages[0] <= self.averages[1] <= 32:
            raise ValueError(f"{key}.averages must be in 1..32: {self.averages}")
        return self


def within(key: str, value: Any, span: Any) -> None:
    held = value in span if isinstance(span, list) else span[0] <= value <= span[1]
    if not held:
        raise ValueError(
            f"{key}: the declared value {value} is the nominal and must be in the range {span}"
        )


def check_protocol_draw(row: Any, reads: set[str]) -> None:
    """``reads``: the options of the family of ``row``. Only those, and the averages, are drawn."""
    if (draw := row.draw) is None:
        return
    key = f"{_PREFIX}.protocols.*.draw"
    if row.file is not None:
        raise ValueError(f"{key}: the timing of a file protocol is read from the file")
    for name in type(draw).model_fields:
        span = getattr(draw, name)
        if span is None:
            continue
        if name != "averages" and name not in reads:
            raise ValueError(f"{key}.{name}: family {row.family} does not read it")
        nominal = getattr(row, name)
        if nominal is None:
            raise ValueError(f"{key}.{name}: declare {name}, the nominal value")
        within(f"{key}.{name}", nominal, span)
    _check_echoes(key, row, draw)


def _check_echoes(key: str, row: Any, draw: Any) -> None:
    """An echo train images on a whole echo, so a range of TE holds one at every spacing."""
    if row.family != "fast_spin_echo" or draw.te_ms is None:
        return
    (low, high), (least, most) = draw.te_ms, draw.echo_spacing_ms or (row.echo_spacing_ms,) * 2
    if math.floor(high / most + 1e-6) < math.ceil(low / most - 1e-6) or (
        least != most and high - low < most
    ):
        raise ValueError(f"{key}.te_ms {draw.te_ms} misses an echo: make it {most:g} ms wide")


def check_scanner_draw(preset: Any) -> None:
    """Each drawn option of ``preset`` has its nominal in the range and what the range reads."""
    if (draw := preset.draw) is None:
        return
    key = f"{_PREFIX}.scanners.*.draw"
    for name in ("acceleration", "center_fraction", "b0_hz_max", "b1_shading", "offset_mm"):
        if (span := getattr(draw, name)) is not None:
            within(f"{key}.{name}", getattr(preset, name), span)
    if draw.line_pattern:
        within(f"{key}.line_pattern", preset.line_pattern, draw.line_pattern)
    span = draw.acceleration or (preset.acceleration, preset.acceleration)
    patterns = draw.line_pattern or [preset.line_pattern]
    if "equispaced" in patterns and math.floor(span[1]) < math.ceil(span[0]):
        raise ValueError(f"{key}: equispaced needs a whole acceleration in {span}")
    if draw.b0_harmonics_factor is not None and not preset.b0_harmonics:
        raise ValueError(f"{key}.b0_harmonics_factor needs b0_harmonics to scale")
    if draw.digitiser_bits is not None:
        if preset.digitiser is None:
            raise ValueError(f"{key}.digitiser_bits needs a digitiser")
        within(f"{key}.digitiser_bits", preset.digitiser.bits, draw.digitiser_bits)
    seen = preset.coils.kind != "seeded" or preset.b0_harmonics or preset.concomitant or preset.magnet
    if draw.offset_mm is not None and not seen:
        raise ValueError(
            f"{key}.offset_mm changes nothing without wire or dielectric coils, b0_harmonics, "
            "magnet or concomitant"
        )


def drawn_extremes(preset: Any) -> list[Any]:
    """``preset`` with the upper ends of what it draws, once per kind of coil its fields use: an
    error that is off in every one of these is off in every item."""
    draw, coils = preset.draw, preset.coils
    names = ("acceleration", "b0_hz_max", "b1_shading") if draw is not None else ()
    top = {name: span[1] for name in names if (span := getattr(draw, name)) is not None}
    out = [preset.model_copy(update=top)]
    if coils.high_field_kind is not None:
        high = coils.model_copy(update={"kind": coils.high_field_kind})
        out.append(out[0].model_copy(update={"coils": high}))
    return out


def drawn_timings(config: Any) -> list[str]:
    """The protocols whose timing differs from item to item."""
    return sorted(n for n, p in config.protocols.items() if p.draw is not None)


def drawn_values(config: Any) -> list[str]:
    """What of ``config`` differs from item to item, by YAML key; empty when nothing is drawn."""
    out = [f"{_PREFIX}.protocols.{n}.draw" for n in drawn_timings(config)]
    for name, scanner in config.scanners.items():
        if scanner.draw is not None:
            out.append(f"{_PREFIX}.scanners.{name}.draw")
        if scanner.coils.redraw != "run":
            out.append(f"{_PREFIX}.scanners.{name}.coils.redraw")
    own = {"patients_draw": config.patients_draw}
    own["saturation.draw"] = config.saturation and config.saturation.draw
    return out + [f"{_PREFIX}.{name}" for name, draw in own.items() if draw is not None]


def timing_role(config: Any, name: str) -> str:
    """What protocols that draw one timing share: an ASL pair, and the contrasts of one TR and TE
    of which one is diffusion weighted (an ADC needs them equal)."""
    row = config.protocols[name]
    if row.asl:
        return "asl"
    same = (row.tr_ms, row.te_ms)
    pair = [p for p in config.protocols.values() if (p.tr_ms, p.te_ms) == same]
    return f"diffusion:{same}" if any(p.b_value > 0 for p in pair) else name


def _check_pairs(config: Any) -> None:
    ranges: dict[str, tuple] = {}
    for name, row in config.protocols.items():
        span = (row.draw.tr_ms, row.draw.te_ms) if row.draw else (None, None)
        if ranges.setdefault(timing_role(config, name), span) != span:
            raise ValueError(
                f"{_PREFIX}.protocols.{name}.draw: it is paired with another protocol of its "
                f"nominal TR and TE and draws their timing: declare the same tr_ms and te_ms"
            )


def check_draws(config: Any) -> None:
    """What the ranges of ``data.scanner_twin`` need from the rest of the block."""
    check_patients_draw(config)
    _check_pairs(config)
    for name, scanner in config.scanners.items():
        draw = scanner.draw
        if draw is None or draw.field_t is None:
            continue
        key = f"{_PREFIX}.scanners.{name}.draw.field_t"
        if config.measured is not None or config.scan is not None:
            raise ValueError(f"{key}: measured and scanned maps hold at one field only")
        span = (draw.field_t.low, draw.field_t.high)
        within(key, scanner.field_t or config.field_t, span)
