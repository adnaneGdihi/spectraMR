"""``data.scanner_twin.phase_contrast``: the velocity-encoded scan of ``item: phase_contrast``.
SIMULATED; every speed is an ASSUMPTION of ``spectramr_io.vessel_flow``, not a measurement.

``data.phase_contrast`` owns the encoding velocity and the scheme, as for every phase-contrast
dataset; this block holds what the simulation needs besides them.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from spectramr.config.schemas.data.scanner_twin_csf import ScannerTwinCsfSchema
from spectramr.config.schemas.data.scanner_twin_flow_field import ScannerTwinFlowFieldSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_vessel_checks import (
    check_cerebral_vessels,
    check_vessels,
)
from spectramr.config.schemas.data.scanner_twin_vessel_physics import ScannerTwinVesselPhysicsSchema
from spectramr.config.schemas.data.scanner_twin_volume import ScannerTwinFlowVolumeSchema

__all__ = [
    "FAMILY",
    "VESSELS_OF",
    "Range",
    "ScannerTwinJetSchema",
    "ScannerTwinPhaseContrastSchema",
    "ScannerTwinVesselSchema",
    "check_phase_contrast",
    "ordered_range",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
#: The protocol family that encodes velocity; ``item: phase_contrast`` alone plays it.
FAMILY = "phase_contrast"
#: The vessels every patient of an anatomy has; the first is the one whose volume flow is served.
VESSELS_OF: dict[str, tuple[str, ...]] = {
    "heart": ("aorta", "left_ventricle", "right_ventricle"),
    "abdomen": ("aorta", "vena_cava", "liver_vein"),
    "brain": (
        "sagittal_sinus",
        "anterior_cerebral",
        "middle_cerebral_left",
        "middle_cerebral_right",
    ),
    "neck": ("carotid_left", "carotid_right", "jugular_left", "jugular_right"),
    "thorax": (),  # flow in a slab alone, as nets
}
Range = tuple[float, float]


def ordered_range(name: str, value: Range | None, below: float | None = None) -> Range | None:
    if value is not None and not (
        0 < value[0] <= value[1] < (float("inf") if below is None else below)
    ):
        top = "" if below is None else f" < {below}"
        raise ValueError(f"scanner_twin vessels: {name} needs 0 < low <= high{top}, got {value}")
    return value


class ScannerTwinVesselSchema(BaseModel):
    """Speeds on the axis of one vessel, each drawn per patient from its range."""

    model_config = _FROZEN

    systolic_cm_s: Range = Field(description="Peak speed in systole.")
    diastolic_cm_s: Range = Field(description="Speed in diastole.")
    reversal_cm_s: Range | None = Field(
        None, json_schema_extra=LATE,
        description="Peak speed backwards after systole, when the blood of an artery turns round; "
        "unset: it does not.",
    )  # fmt: skip
    wave: tuple[float, ...] | None = Field(
        None, min_length=2, json_schema_extra=LATE,
        description="Values of the speed at equal steps over a beat from the R wave on: 0 is the "
        "diastolic speed, 1, the largest, the systolic one; unset: a half sine in systole.",
    )  # fmt: skip

    @model_validator(mode="after")
    def one_shape(self) -> ScannerTwinVesselSchema:
        if self.wave is None:
            return self
        if self.reversal_cm_s is not None:
            raise ValueError("speeds.*: wave holds the reversal; unset reversal_cm_s")
        if not (all(map(isfinite, self.wave)) and max(self.wave) == 1.0):
            raise ValueError(f"speeds.*.wave needs finite values, the largest 1, got {self.wave}")
        return self

    @field_validator("systolic_cm_s", "diastolic_cm_s", "reversal_cm_s")
    @classmethod
    def ordered(cls, value: Range | None, info: Any) -> Range | None:
        return ordered_range(f"speeds.*.{info.field_name}", value)


class ScannerTwinJetSchema(BaseModel):
    """A stenosis: the flow of ``vessel`` passes a narrower core and rests beside it."""

    model_config = _FROZEN

    vessel: str = Field(description="The narrowed vessel; every listed anatomy must have it.")
    narrowing: Range = Field(
        (0.3, 0.6), description="Range of the share of the radius that is lost, drawn per patient."
    )
    peak_cm_s: Range | None = Field(
        None,
        description="Range of the systolic speed on the axis; unset: the volume flow of the vessel "
        "is kept.",
    )
    share: float = Field(
        1.0,
        gt=0,
        le=1,
        description="Share of the patients that have the stenosis, drawn per patient.",
        json_schema_extra=LATE,
    )
    centre_mm: float | None = Field(
        None,
        allow_inf_nan=False,
        description="In a slab, where the throat is: the height of a vessel through the slices, or "
        "the way along a cerebral vessel or a part of a net. Unset: the middle slice, or the middle of the way.",
        json_schema_extra=LATE,
    )
    length_mm: float | None = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        description="In a slab, the length of the narrowing; unset: 30 mm.",
        json_schema_extra=LATE,
    )

    @field_validator("narrowing", "peak_cm_s")
    @classmethod
    def ordered(cls, value: Range | None, info: Any) -> Range | None:
        limit = 0.95 if info.field_name == "narrowing" else None
        return ordered_range(f"jet.{info.field_name}", value, limit)


class ScannerTwinPhaseContrastSchema(BaseModel):
    """One slice, or a slab, scanned once per velocity encoding, and once per heart phase of a gated cine."""

    model_config = _FROZEN

    axis: Literal["x", "y", "z"] = Field(
        "z", description="Encoded direction of encoding_scheme: two_point; z is through the slice."
    )
    reference: Literal["compensated", "opposite"] = Field(
        "compensated",
        description="First scan of the acquisition: velocity-compensated, or (two_point) encoded "
        "the other way.",
    )
    heart_phases: int = Field(
        1,
        ge=1,
        le=64,
        description="Phases of an ideally gated cine; 1: one scan at the mean velocity of the beat.",
    )
    profile: Literal["laminar", "plug"] = Field(
        "laminar", description="Speed across the lumen: parabolic, or the same everywhere."
    )
    inflow: bool = Field(True, description="Blood that enters the slice is fresh, so brighter.")
    speed_scale: Range = Field(
        (1.0, 1.0), description="Range of a factor on every speed, drawn per patient."
    )
    speeds: dict[str, ScannerTwinVesselSchema] = Field(
        default_factory=dict,
        description="Speeds of named vessels; the others keep those of spectramr_io.",
    )
    jet: ScannerTwinJetSchema | None = Field(None, description="A stenosis; unset: none.")
    cerebral_vessels: Literal["disc", "path"] = Field(
        "disc",
        description="The middle cerebral arteries of a brain in one slice: discs, or bands along x, the "
        "way they run.",
        json_schema_extra=LATE,
    )
    line_sampling: Literal["same", "per_phase"] = Field(
        "same", description="Lines of the heart phases: the same ones, or drawn for each phase."
    )
    views: int | None = Field(
        None,
        ge=1,
        description="A slab scanned over real beats: lines, each with all its encodings, that are read "
        "over and over between two R waves; unset: an ideally gated cine.",
        json_schema_extra=LATE,
    )
    volume: ScannerTwinFlowVolumeSchema | None = Field(
        None,
        description="Partitions of a 3-D encoded slab, scanned in every phase and encoding; unset: "
        "one slice.",
        json_schema_extra=LATE,
    )
    vessel_physics: ScannerTwinVesselPhysicsSchema | None = Field(
        None,
        description="In a slab: vessels that branch, walls that move, turbulence; unset: none.",
        json_schema_extra=LATE,
    )

    csf: ScannerTwinCsfSchema | None = Field(
        None, description="CSF of a brain that moves with the heartbeat; unset: it rests.",
        json_schema_extra=LATE,
    )  # fmt: skip

    flow_field: ScannerTwinFlowFieldSchema | None = Field(
        None, description="Blood whose velocity is read from a file, in place of the vessels; unset: none.",
        json_schema_extra=LATE,
    )  # fmt: skip

    @field_validator("speed_scale")
    @classmethod
    def ordered(cls, value: Range) -> Range | None:
        return ordered_range("speed_scale", value)


def _unsimulated(config: Any) -> dict[str, bool]:
    """What a velocity-encoded scan is not simulated with and the table of item kinds does not name."""
    out = {
        "play_sum: tissues": config.play_sum not in (None, "cells"),
        "scan_sum: separable": config.scan_sum != "auto",
        "blood_outflow: false": not config.blood_outflow,
    }
    for name, scanner in config.scanners.items():
        key, errors = f"scanners.{name}", scanner.errors
        out |= {
            f"{key}.offset_mm": scanner.offset_mm != 0,
            f"{key}.n_coils": scanner.n_coils is not None,
            f"{key}.errors.gradient_nonlinearity": errors is not None
            and errors.gradient_nonlinearity is not None,
        }
    return out






def check_phase_contrast(config: Any) -> None:
    """The kind, its protocol family and its patients go together; refuse what the scan has no
    model of."""
    where = "scanner_twin (item: phase_contrast)"
    row = config.phase_contrast
    for name, p in config.protocols.items():
        if (p.file is None and p.family == FAMILY) != (row is not None):
            raise ValueError(
                f"scanner_twin.protocols.{name}: family phase_contrast is played by item: "
                "phase_contrast, and by it alone"
            )
    if row is None:
        return
    anatomies = sorted({p.split("/")[0] for p in config.patients})
    if other := [a for a in anatomies if a not in VESSELS_OF]:
        raise ValueError(f"{where}: {other} have no named vessels; use {sorted(VESSELS_OF)}")
    if row.volume and (stated := [n for n, p in config.protocols.items() if p.ideal_spoiling]):
        raise ValueError(f"scanner_twin.protocols.{stated[0]}.ideal_spoiling: a slab always assumes it")
    if found := [name for name, on in _unsimulated(config).items() if on]:
        raise ValueError(
            f"{where} is not simulated with scanner_twin.{', scanner_twin.'.join(found)}"
        )
    check_cerebral_vessels(row, anatomies)
    if row.volume is None and row.vessel_physics is not None:
        raise ValueError("scanner_twin.phase_contrast.vessel_physics is read in a slab: state volume")
    if row.volume is None and (still := [a for a in anatomies if not VESSELS_OF[a]]):
        raise ValueError(f"{where}: the vessels of {still} flow in a slab alone: state phase_contrast.volume")
    if row.volume is None:
        check_vessels(row, anatomies, VESSELS_OF, "scanner_twin.phase_contrast")
    if row.volume is None and row.jet is not None and (row.jet.centre_mm, row.jet.length_mm) != (None, None):
        raise ValueError(
            "scanner_twin.phase_contrast.jet: centre_mm and length_mm are read in a slab; a slice "
            "is at the throat"
        )
    if row.line_sampling == "per_phase":
        if row.heart_phases == 1:
            raise ValueError(
                "scanner_twin.phase_contrast.line_sampling: per_phase needs heart_phases above 1"
            )
        if fixed := [n for n, s in config.scanners.items() if s.line_pattern != "random"]:
            raise ValueError(
                "scanner_twin.phase_contrast.line_sampling: per_phase draws lines, and "
                f"line_pattern: equispaced of scanners {fixed} draws none"
            )
