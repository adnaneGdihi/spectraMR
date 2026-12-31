"""``data.scanner_twin.scanners``: one scanner's field, coils, noise, converter and errors."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from spectramr.config.schemas.data.scanner_twin_anatomy import Anatomy, late_entries
from spectramr.config.schemas.data.scanner_twin_coils import check_coil_field, check_coil_redraw
from spectramr.config.schemas.data.scanner_twin_dielectric import DielectricSchema
from spectramr.config.schemas.data.scanner_twin_digitiser import DigitiserSchema
from spectramr.config.schemas.data.scanner_twin_draw import (
    CoilVarySchema,
    ScannerDrawSchema,
    check_scanner_draw,
)
from spectramr.config.schemas.data.scanner_twin_errors import Harmonic, ScannerTwinErrorsSchema
from spectramr.config.schemas.data.scanner_twin_fat import Share
from spectramr.config.schemas.data.scanner_twin_magnet import (
    MagnetSchema,
    PrescanSchema,
    SolverSchema,
)
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_receive import ReceiveSchema, check_receive_draw
from spectramr.config.schemas.data.scanner_twin_reception import check_coupling, check_covariance
from spectramr.config.schemas.data.scanner_twin_session_drift import SessionDriftSchema
from spectramr.config.schemas.data.scanner_twin_snr import check_snr, named_snr

__all__ = ["Anatomy", "ScannerTwinCoilSchema", "ScannerTwinPresetSchema"]

Axis = Literal["x", "y", "z"]
_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)


#: Fields of ``coils`` that every kind of coil reads.
_SERVED = {
    "coil_coupling", "map_phase", "maps", "maps_acs_lines", "noise_covariance", "redraw",
}  # fmt: skip
#: And that wire loops read besides their geometry.
_WIRE = {"shift_mm", "vary", "high_field_kind"}


class ScannerTwinCoilSchema(BaseModel):
    """The receive coils. Wire loops (``loop_ring``, ``solenoid``) are quasi-static, up to 1.5 T;
    ``dielectric`` is a SYNTHETIC wavelength model above it, which also sets the transmit field."""

    model_config = _FROZEN

    kind: Literal["seeded", "loop_ring", "solenoid", "dielectric", "solver"] = Field(
        "seeded",
        description="seeded: smooth random maps at any field; loop_ring: n_coils loops around z; "
        "solenoid: n_coils sections along z, for a magnet with B0 across the bore; solver: those of solver.file.",
    )
    radius_mm: float = Field(140.0, gt=0, description="Radius of the ring's cylinder or solenoid.")
    loop_radius_mm: float = Field(60.0, gt=0, description="Radius of each loop of the ring.")
    length_mm: float = Field(200.0, gt=0, description="Length of the whole solenoid.")
    turns: int = Field(8, ge=1, description="Turns of each section of the solenoid.")
    turn_deg: float = Field(0.0, description="Turn of the ring about z.", json_schema_extra=LATE)
    shift_mm: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0), description="Shift of the array along x, y and z.", json_schema_extra=LATE)
    redraw: Literal["run", "patient", "item"] = Field(
        "run",
        description="run: one set of coils. patient, item: coils drawn anew; probe and held-out "
        "patients get coils no training item had.", json_schema_extra=LATE)
    vary: CoilVarySchema | None = Field(
        None, description="What a redraw changes of wire loops.", json_schema_extra=LATE)
    high_field_kind: Literal["seeded", "dielectric"] | None = Field(
        None,
        description="The kind of wire loops above 1.5 T, where they are no coil; needed by a field "
        "range that crosses it.", json_schema_extra=LATE)
    dielectric: DielectricSchema | None = Field(
        None, description="Size and medium of the dielectric model.", json_schema_extra=LATE)
    solver: SolverSchema | None = Field(
        None, description="File of kind: solver.", json_schema_extra=LATE)
    map_phase: Literal["exact", "first_coil"] = Field(
        "exact",
        description="exact: the maps hold the whole phase, and the image is real. first_coil: as "
        "maps estimated from a scan, relative to coil 0; the image keeps the phase of that coil and "
        "a constant one drawn per scan.", json_schema_extra=LATE)

    maps: Literal["exact", "espirit"] = Field(
        "exact",
        description="The coil maps served. exact: those of the simulation. espirit: estimated from "
        "the calibration lines of the input scan, as the maps of the M4Raw arms: 0 outside the head.",
        json_schema_extra=LATE,
    )
    maps_acs_lines: int = Field(24, ge=8, description="Size of the square espirit calibrates on.", json_schema_extra=LATE)
    noise_covariance: list[list[tuple[float, float]]] | Literal["committed_m4raw"] | None = Field(
        None,
        description="[real, imaginary] covariance of the noise of each pair of coils, mean diagonal 1; "
        "committed_m4raw: that of the four M4Raw coils, as ssdu.noise_covariance names it. "
        "Unset: independent and equal.",
        json_schema_extra=LATE,
    )

    coil_coupling: list[list[tuple[float, float]]] | None = Field(
        None,
        description="[real, imaginary] matrix that mixes the coils' signals and noise before the "
        "converter. Input, target and coil maps all have it. Unset: no coupling.",
        json_schema_extra=LATE,
    )

    _covariance = field_validator("noise_covariance")(check_covariance)
    _coupling = field_validator("coil_coupling")(check_coupling)

    @model_validator(mode="after")
    def validate_kind(self) -> ScannerTwinCoilSchema:
        reads = {
            "loop_ring": {"radius_mm", "loop_radius_mm", "turn_deg"} | _WIRE,
            "solenoid": {"radius_mm", "length_mm", "turns"} | _WIRE,
        }.get(self.kind, set())
        if "dielectric" in (self.kind, self.high_field_kind):
            reads = reads | {"dielectric"}
        if self.kind == "solver":
            reads = {"solver"}
            if self.solver is None or self.redraw != "run":
                raise ValueError(
                    "scanner_twin.scanners.*.coils: kind solver needs solver.file and redraw: run, as "
                    "its coils are those of a file"
                )
        fields = type(self).model_fields
        unread = sorted(
            name for name in set(fields) - reads - _SERVED - {"kind"}
            if getattr(self, name) != fields[name].default
        )  # fmt: skip
        if unread:
            raise ValueError(f"scanner_twin.scanners.*.coils: {self.kind} does not read {unread}")
        check_coil_redraw(self)
        return self


class ScannerTwinPresetSchema(BaseModel):
    """One scanner: field, noise level (per anatomy, standing for its receive coil), field errors."""

    model_config = _FROZEN
    _named = model_validator(mode="before")(named_snr)

    field_t: float | None = Field(
        None, gt=0, description="Field strength; unset: that of scanner_twin."
    )
    n_coils: int | None = Field(
        None,
        ge=1,
        description="Receive coils of this scanner, at most scanner_twin.n_coils; unset: that "
        "many. The items hold scanner_twin.n_coils channels, the others zero.", json_schema_extra=LATE)
    snr0: dict[Anatomy, float] = Field(
        default_factory=dict,
        description="SNR of unit signal for 1 mm^3 and 1 s at snr0_field_t, per anatomy.",
        json_schema_extra=late_entries("snr0"),
    )
    snr0_field_t: float = Field(
        3.0,
        gt=0,
        description="Field at which snr0 was measured; the 3 T defaults are far too noisy for a "
        "low-field head coil.",
    )
    snr_preset: str | None = Field(None, json_schema_extra=LATE, description="Instead of snr0 and "
        "snr0_field_t, which it sets: a named scanner of spectramr_io.snr_presets.SNR_PRESETS.")
    noise_crossover_t: float = Field(
        0.5, gt=0, description="Field below which coil noise dominates and SNR falls as B^(7/4)."
    )
    snr_exponent: float | None = Field(
        None,
        ge=1,
        le=2,
        description="Growth of the signal-to-noise ratio with the field above 3 T, as "
        "field^snr_exponent. Unset: that of the library, 1.",
        json_schema_extra=LATE,
    )
    acceleration: float = Field(4.0, ge=1.0, description="Undersampling of the input scan.")
    center_fraction: float = Field(0.08, ge=0.0, le=1.0, description="Calibration line share.")
    line_pattern: Literal["random", "equispaced"] = Field(
        "random",
        description="The lines sampled beside the calibration lines. random: 1/acceleration of all "
        "lines in total. equispaced: every acceleration-th line, which folds the image coherently.", json_schema_extra=LATE)
    target_scanner: Literal["same", "ideal"] = Field(
        "same",
        description="The scanner of the target scan of item: scan. ideal: uniform B0 and B1+ and "
        "no concomitant fields, with the same sequence, coils and tissue.",
    )
    target_receive: Literal["same", "uniform"] = Field(
        "same",
        description="item: scan or phase_contrast: uniform takes the receive shading of the coils "
        "out of the target image.",
        json_schema_extra=LATE,
    )
    fat_suppression: Share | dict[str, Share] | None = Field(
        None,
        description="Share of the fat signal removed on this scanner, instead of that of the protocol: "
        "one number, or one per named protocol. Unset: the protocol's.",
        json_schema_extra=LATE,
    )
    b0_axis: Axis = Field(
        "z",
        description="Direction of the static field; x or y in a Halbach magnet. Metal, blood and iron follow it.",
    )
    b0_hz_max: float = Field(30.0, ge=0.0, description="Peak of the smooth off-resonance map.")
    b0_harmonics: dict[Harmonic, float] = Field(
        default_factory=dict,
        description="Fixed off-resonance of the magnet: Hz of each solid harmonic at b0_radius_mm.",
    )
    b0_radius_mm: float = Field(100.0, gt=0, description="Reference radius of b0_harmonics.")
    magnet: MagnetSchema | None = Field(
        None,
        description="A Halbach magnet, whose field map is added to the off-resonance; b0_axis x or y.",
        json_schema_extra=LATE,
    )
    prescan: PrescanSchema | None = Field(
        None,
        description="Shim, flip angle and receiver gain, set on each patient before its scans.",
        json_schema_extra=LATE,
    )
    b1_range: tuple[float, float] = Field((0.9, 1.1), description="Range of the flip scale.")
    b1_shading: float = Field(
        0.0, ge=0, lt=0.5, description="Peak of the smooth relative variation of the flip scale."
    )
    offset_mm: float = Field(0.0, description="Position of the slice along z from the isocentre.")
    head_offset_mm: dict[Literal["x", "y"], tuple[float, float]] | None = Field(
        None,
        description="item: scan or session, brain: ranges of the head's place from the image centre, "
        "drawn uniformly per scan. y counts down the rows and x along the columns.",
        json_schema_extra=LATE,
    )
    concomitant: bool = Field(
        False, description="Add the exact concomitant fields of the gradients."
    )
    coils: ScannerTwinCoilSchema = Field(
        default_factory=ScannerTwinCoilSchema, description="Receive coils."
    )
    errors: ScannerTwinErrorsSchema | None = Field(
        None, description="Errors the reconstruction does not know; unset: none."
    )
    digitiser: DigitiserSchema | None = Field(
        None, description="Converter of the input scan; unset: exact samples."
    )
    receive: ReceiveSchema | None = Field(
        None, description="Band, interference and echo error of the receiver, in the input scan.",
        json_schema_extra=LATE)
    session_drift: SessionDriftSchema | None = Field(
        None, description="item: session or stack: change of field and gradients from scan to scan.",
        json_schema_extra=LATE)
    artefacts: dict[Literal["emi", "spike"], float] = Field(
        default_factory=dict,
        description="Severity in (0, 1] of the degradations the engine does not simulate, added to "
        "the sampled lines of the input scan: emi (interference tones), spike (RF spikes).",
    )
    draw: ScannerDrawSchema | None = Field(
        None, description="Ranges drawn per item; unset: the values above.", json_schema_extra=LATE)

    @field_validator("artefacts")
    @classmethod
    def severities(cls, value: dict[str, float]) -> dict[str, float]:
        if not all(0 < v <= 1 for v in value.values()):
            raise ValueError(f"scanner_twin.scanners.*.artefacts needs 0 < severity <= 1: {value}")
        return value

    @property
    def least_center_fraction(self) -> float:
        """The smallest calibration share any item of this preset samples."""
        drawn = self.draw.center_fraction if self.draw is not None else None
        return drawn[0] if drawn else self.center_fraction

    @property
    def played(self) -> bool:
        """Whether every protocol needs the sequence engine: the closed form knows none of these."""
        errors = self.errors
        shaped = errors is not None and (errors.needs_engine or errors.slice_profile != "uniform")
        return self.concomitant or shaped

    @model_validator(mode="after")
    def shading_to_remove(self) -> ScannerTwinPresetSchema:
        if self.target_receive == "uniform" and (
            self.coils.kind == "seeded" or self.coils.maps != "exact"
        ):
            raise ValueError(
                "scanner_twin.scanners.*.target_receive: uniform needs wire or dielectric coils "
                "(seeded maps leave no shading) and coils.maps: exact"
            )
        return self

    @model_validator(mode="after")
    def validate_ranges(self) -> ScannerTwinPresetSchema:
        if self.line_pattern == "equispaced" and self.acceleration % 1:
            raise ValueError(
                "scanner_twin.scanners.*.line_pattern: equispaced needs a whole acceleration, got "
                f"{self.acceleration}"
            )
        low, high = self.b1_range
        if not 0 < low <= high:
            raise ValueError(
                f"scanner_twin.scanners.*.b1_range must be 0 < low <= high: {low, high}"
            )
        check_snr(self)
        check_scanner_draw(self)
        check_receive_draw(self)
        check_coil_field(self)
        return self
