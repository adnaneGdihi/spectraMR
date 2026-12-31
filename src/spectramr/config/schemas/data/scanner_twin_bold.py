"""Options of ``data.scanner_twin.functional`` for published sizes: veins, head motion and
physiological noise of a BOLD run. The sizes and their sources are those of ``spectramr_io``."""

from __future__ import annotations

from itertools import pairwise
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_grid import fov_of, pair
from spectramr.config.schemas.data.scanner_twin_head_motion import ScannerTwinHeadMotionSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.core.native_extension import extension_submodule

__all__ = [
    "MEASURED_T",
    "RATIOS_AT_3T",
    "ScannerTwinBalloonSchema",
    "ScannerTwinNoiseSchema",
    "ScannerTwinRunMotionSchema",
    "ScannerTwinVeinsSchema",
    "check_echoes",
    "check_published",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
#: Fields in T between which the published sizes were measured.
MEASURED_T = (0.5, 7.0)
#: The two measured ratios of physiological noise to signal, both at 3 T.
RATIOS_AT_3T = ("kruger_2001", "gonzalez_castillo_2011")


class ScannerTwinVeinsSchema(BaseModel):
    """Draining veins at the surface of the regions: a larger and later response."""

    model_config = _FROZEN

    ratio: float | None = Field(
        None, ge=1, description="Fall of R2* over that of the tissue; unset: the published one."
    )
    delay_s: float = Field(1.3, ge=0, description="Delay after the tissue.")
    share: float = Field(0.1, gt=0, lt=1, description="Share of the cells of a region.")
    spin_echo: float | None = Field(
        None, ge=0, json_schema_extra=LATE,
        description="Fall of R2 over that of the tissue in a spin echo; spin_echo_planar needs it, for no "
        "value is published.",
    )  # fmt: skip
    vessels: tuple[Literal["sagittal_sinus"], ...] = Field(
        (), json_schema_extra=LATE,
        description="Large veins painted into the slices that drain the regions near them, in place of a share "
        "of the cells of a region. An item whose regions are all farther than reach_mm stops the run.",
    )  # fmt: skip
    reach_mm: float = Field(
        15.0, gt=0, json_schema_extra=LATE,
        description="How far from a region the cells of vessels follow it.",
    )  # fmt: skip

    @model_validator(mode="after")
    def read_in_full(self) -> ScannerTwinVeinsSchema:
        unread = "share" if self.vessels else "reach_mm"
        if getattr(self, unread) != type(self).model_fields[unread].default:
            where = "with vessels, which are veins as a whole" if self.vessels else "without vessels"
            raise ValueError(f"scanner_twin.functional.veins.{unread} is not read {where}")
        return self


class ScannerTwinBalloonSchema(BaseModel):
    """The balloon model: the response is that of the blood flow, and the fall of R2* follows from the venous
    blood and its deoxyhaemoglobin. Assumptions of ``spectramr_io.functional_balloon``."""

    model_config = _FROZEN

    flow_change: float = Field(
        0.5, gt=0, le=2, description="Rise of the blood flow over rest at sustained activity."
    )
    transit_s: float = Field(2.0, ge=0.5, description="Time blood takes through the veins.")
    alpha: float = Field(0.38, gt=0, lt=1, description="Exponent of the volume against the flow.")
    extraction: float = Field(0.4, gt=0, lt=1, description="Oxygen extraction at rest.")
    flow_t1: bool = Field(True, description="Fresh blood shortens the T1 that is seen.")


class ScannerTwinNoiseSchema(BaseModel):
    """Random fluctuations in proportion to the signal, which make the temporal SNR saturate."""

    model_config = _FROZEN

    ratio: float | Literal["kruger_2001", "gonzalez_castillo_2011"] | None = Field(
        None,
        description="Noise over signal of grey matter: a number, one of the two ratios measured at "
        "3 T, or unset for the published one of the field.",
    )
    patient_spread: float = Field(0.1, ge=0, description="Of the ratio between patients.")
    cycle_length_mm: float | None = Field(
        None, gt=0, json_schema_extra=LATE,
        description="Width of the patterns of the breath and the heart, unset: the library's 5 mm.",
    )  # fmt: skip

    @model_validator(mode="after")
    def positive(self) -> ScannerTwinNoiseSchema:
        if isinstance(self.ratio, float) and not 0 < self.ratio < 1:
            raise ValueError(f"scanner_twin.functional.nuisance.noise.ratio: 0 < {self.ratio} < 1")
        return self


class ScannerTwinRunMotionSchema(ScannerTwinHeadMotionSchema):
    """``adults`` (the default) and ``children`` wander about their place by the displacement measured in
    people of 20 to 27 and of 5 to 6 years. ``kind: walk`` is a random walk with lasting jerks."""

    # Not LATE: digests from before the default changed must not match those of today.
    kind: Literal["walk", "adults", "children"] = Field("adults", description="How the head moves.")

    @model_validator(mode="after")
    def sized_by_the_group(self) -> ScannerTwinRunMotionSchema:
        fields = type(self).model_fields
        walk = [k for k in fields if k.startswith(("walk_", "jerk_"))]
        if self.kind != "walk" and (
            unread := [k for k in walk if getattr(self, k) != fields[k].default]
        ):
            raise ValueError(
                f"scanner_twin.functional.nuisance.motion: kind {self.kind} does not read {unread}; "
                "kind: walk does"
            )
        return self


def check_echoes(config: Any) -> None:
    """Refuse veins that a spin echo has no value for, and echoes that one excitation does not hold."""
    row, key = config.functional, "scanner_twin.functional"
    refocused = [n for n, p in config.protocols.items() if p.family == "spin_echo_planar"]
    if row.veins is not None and (row.veins.spin_echo is None) == bool(refocused):
        why = f"needed by the spin echoes of protocols {refocused}" if refocused else "read by none"
        if refocused or row.veins.spin_echo is not None:
            raise ValueError(f"{key}.veins.spin_echo: {why}")
    if (times := row.echo_times_ms) is None:
        return
    gap = min(later - earlier for earlier, later in pairwise(times))
    for name, p in config.protocols.items():
        if p.family != "echo_planar":
            raise ValueError(f"{key}.echo_times_ms: protocols.{name} is {p.family}, not echo_planar")
        if times[0] != p.te_ms or gap <= 0:
            raise ValueError(
                f"{key}.echo_times_ms: rising times that begin at te_ms of {name}, {p.te_ms:g}, got {times}"
            )
        try:
            train = _train_ms(config, p, row.slice_mm)
        except ValueError as exc:
            raise ValueError(f"scanner_twin.protocols.{name}: {exc}") from exc
        if gap <= train:
            raise ValueError(
                f"{key}.echo_times_ms: {name} reads an echo for {train:.1f} ms, so the next one is at least "
                f"that much later, got {times}; raise the gaps, or lower the matrix or dwell_us"
            )


def _train_ms(config: Any, protocol: Any, slice_mm: float) -> float:
    """From the first to the last sample of one echo."""
    library = extension_submodule(
        "data.scanner_twin.functional", "sequence_library", ("parsed_sequence",)
    )
    [event, *_] = events = library.parsed_sequence(
        protocol.family, matrix=pair(config.matrix), fov_mm=fov_of(config, "brain"),
        slice_mm=slice_mm, te_ms=protocol.te_ms, tr_ms=protocol.tr_ms, flip_deg=protocol.flip_deg,
        dwell_us=protocol.dwell_us,
    ).timeline()  # fmt: skip
    return 1e3 * float(events[-1].sample_times_s.max() - event.sample_times_s.min())


def check_published(config: Any) -> None:
    """Refuse a published size at a field where it was not measured."""
    row = config.functional
    noise = getattr(row.nuisance, "noise", None)
    ratio = getattr(noise, "ratio", None)
    named = {
        "amplitude_per_s: published": row.amplitude_per_s == "published",
        "nuisance: published": row.nuisance == "published",
        "nuisance.noise": noise is not None,
        "veins": row.veins is not None and row.veins.ratio is None,
        "r2_prime published, or unset": config.r2_prime != "assumed" and config.r2_prime != "off",
    }
    for name, preset in config.scanners.items():
        span = preset.draw.field_t if preset.draw is not None else None
        fields = (span.low, span.high) if span else (preset.field_t or config.field_t,)
        for key in (k for k, on in named.items() if on):
            if not (MEASURED_T[0] <= min(fields) and max(fields) <= MEASURED_T[1]):
                raise ValueError(
                    f"scanner_twin (item: series) {key}: measured from {MEASURED_T[0]} to "
                    f"{MEASURED_T[1]} T, scanners.{name} is at {fields} T"
                )
        if ratio in RATIOS_AT_3T and set(fields) != {3.0}:
            raise ValueError(
                f"scanner_twin.functional.nuisance.noise.ratio {ratio} was measured at 3 T, "
                f"scanners.{name} is at {fields} T"
            )
