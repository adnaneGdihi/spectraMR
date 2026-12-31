"""``data.scanner_twin.scanners.*.digitiser``: the receiver's analogue-to-digital converter."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = ["DigitiserSchema"]

_KEY = "scanner_twin.scanners.*.digitiser"


class DigitiserSchema(BaseModel):
    """The receiver's analogue-to-digital converter. What it does to the samples is in the input
    alone."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    bits: int = Field(16, ge=2, le=24, description="Bits per component.")
    fill: float = Field(
        0.8, gt=0, allow_inf_nan=False, description="Scan peak over full scale; above 1 it clips."
    )
    oversampling: int = Field(
        1, ge=1, le=2**20, description="Conversions averaged into one delivered sample."
    )
    gain: Literal["common", "per_coil"] = Field(
        "common",
        description="common: one gain, set by the largest sample of all coils. per_coil: each coil has "
        "its own, undone in the samples.",
        json_schema_extra=LATE,
    )
    coil_gain: list[tuple[float, float]] | None = Field(
        None,
        min_length=1,
        description="[real, imaginary] factor left on each coil, which the reconstruction does not "
        "know. Unset: none.",
        json_schema_extra=LATE,
    )
    cubic: float = Field(
        0.0,
        ge=-1 / 3,
        le=1 / 3,
        description="Nonlinearity: v + cubic v^3 / full_scale^2 is delivered of an input v.",
        json_schema_extra=LATE,
    )
    clock_jitter_ps: float = Field(
        0.0,
        ge=0,
        allow_inf_nan=False,
        description="Rms error (ps) of the instants of a converter that samples the carrier itself; "
        "needs carrier_mhz.",
        json_schema_extra=LATE,
    )
    carrier_mhz: float | None = Field(
        None, gt=0, description="Carrier that the clock samples.", json_schema_extra=LATE
    )

    @model_validator(mode="after")
    def validate_options(self) -> DigitiserSchema:
        if self.coil_gain is not None and not all(any(pair) for pair in self.coil_gain):
            raise ValueError(f"{_KEY}.coil_gain: a coil of gain 0 receives nothing")
        if bool(self.clock_jitter_ps) != (self.carrier_mhz is not None):
            raise ValueError(f"{_KEY}: clock_jitter_ps and carrier_mhz are set together")
        return self
