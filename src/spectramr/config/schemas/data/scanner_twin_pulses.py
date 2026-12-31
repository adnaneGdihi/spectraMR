"""``data.scanner_twin.protocols.*.pulses``: RF pulses played from their samples instead of as rotations, with
pulses of one's own, an offset slice, and several transmit channels."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_options import changed

__all__ = ["DESIGNS", "DesignSchema", "PulsesSchema", "TransmitSchema", "check_pulses"]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True, allow_inf_nan=False)
_KEY = "scanner_twin.protocols.*.pulses"

#: The pulses that can be designed, to the letter of their use in a ``.seq`` file.
DESIGNS = {"excitation": "e", "refocusing": "r", "inversion": "i"}
_READS = {
    "slr": {"tbw", "phase", "ripple_in", "ripple_out"},
    "adiabatic": {"bandwidth_hz", "peak_hz", "cutoff"},
}


class DesignSchema(BaseModel):
    """One pulse of ``spectramr_io.rf_design``, as long as the protocol's ``pulse_ms``."""

    model_config = _FROZEN

    design: Literal["slr", "adiabatic"] = Field(
        "slr",
        description="slr: Shinnar-Le Roux, for a sharper slice; adiabatic: a hyperbolic secant, whose "
        "flip angle does not follow B1.",
    )
    tbw: float = Field(4.0, description="slr: time times bandwidth.")
    phase: Literal["linear", "minimum", "maximum"] = Field("linear", description="slr: its phase.")
    ripple_in: float = Field(0.01, description="slr: ripple inside the slice.")
    ripple_out: float = Field(0.01, description="slr: ripple outside the slice.")
    bandwidth_hz: float | None = Field(None, description="adiabatic: width of the sweep.")
    peak_hz: float | None = Field(None, description="adiabatic: peak of gamma B1 / 2 pi.")
    cutoff: float = Field(0.01, description="adiabatic: amplitude at the ends over the peak.")
    step_us: int = Field(10, ge=1, description="Length of a sample.")

    @model_validator(mode="after")
    def reads(self) -> DesignSchema:
        every = _READS["slr"] | _READS["adiabatic"]
        if unread := sorted(changed(self, every - _READS[self.design])):
            raise ValueError(f"{_KEY}: design {self.design} does not read {unread}")
        if self.design == "adiabatic" and None in (self.bandwidth_hz, self.peak_hz):
            raise ValueError(f"{_KEY}: design adiabatic needs bandwidth_hz and peak_hz")
        return self


class TransmitSchema(BaseModel):
    """The channels of a transmit array and their static shim."""

    model_config = _FROZEN

    file: str = Field(
        description="An .npz in the layout of spectramr_io.solver_maps, whose b1_minus holds B1+ of each "
        "channel. They are scaled to a root sum of squares of 1 in the mean over the image."
    )
    weights: list[tuple[float, float]] = Field(
        min_length=1, description="[real, imaginary] weight of each channel."
    )


class PulsesSchema(BaseModel):
    """Every cell gets the rotation that the samples of a pulse make at its own frequency, place and B1."""

    model_config = _FROZEN

    tolerance: float = Field(1e-3, description="Error of a rotation by interpolation.")
    relaxation_bound: float = Field(
        0.05,
        description="Largest error of leaving out relaxation during a pulse; above it a play is refused.",
    )
    slice_bins: int = Field(45, description="Bins through the slice. The time grows with them.")
    slice_extent: float = Field(3.0, description="Slice thicknesses that the bins span.")
    slice_offset_mm: float = Field(
        0.0, description="Place of the slice along z: offset_mm of every scanner."
    )
    excitation: DesignSchema | None = Field(None, description="Unset: the library's sinc.")
    refocusing: DesignSchema | None = Field(None, description="Unset: the library's sinc.")
    inversion: DesignSchema | None = Field(None, description="Unset: the library's sinc.")
    transmit: TransmitSchema | None = Field(None, description="Unset: one channel.")

    @property
    def shapes_file(self) -> bool:
        """Whether it changes the written sequence and not only how it is played."""
        return bool(self.slice_offset_mm or self.designs())

    def designs(self) -> dict[str, DesignSchema]:
        return {name: row for name in DESIGNS if (row := getattr(self, name)) is not None}


#: Of ``errors``: what full pulses do not serve.
_UNSERVED = ("gradient_delay_us", "eddy", "gradient_nonlinearity", "line_terms")


def _beside(config: Any, row: Any) -> dict[str, Any]:
    """Settings of ``data.scanner_twin`` that a protocol with ``pulses`` cannot stand beside."""
    offset = row.pulses.slice_offset_mm
    out = {
        "blood_flow": config.blood_flow,
        "play_sum": config.play_sum not in (None, "cells"),
        "volume.imaging: closed_form": config.volume and config.volume.imaging != "engine",
    }
    array = row.pulses.transmit is not None
    if array:
        out |= {"physiology": config.physiology, "volume": config.volume}
    for name, scanner in config.scanners.items():
        key, errors = f"scanners.{name}", scanner.errors
        out[f"{key}.offset_mm {scanner.offset_mm:g}, not slice_offset_mm {offset:g}"] = (
            scanner.offset_mm != offset
        )
        out[f"{key}.draw.offset_mm"] = scanner.draw and scanner.draw.offset_mm
        if errors is not None:
            wrong = {n: getattr(errors, n) for n in _UNSERVED}
            wrong["gradient_delay_us"] = any(errors.gradient_delay_us)
            wrong["slice_profile"] = errors.slice_profile != "uniform"
            wrong["motion"] = array and errors.motion
            out |= {f"{key}.errors.{n}": v for n, v in wrong.items()}
    return out


def check_pulses(config: Any) -> None:
    """Refuse what the library does not play with full pulses, by name."""
    for name, row in config.protocols.items():
        if row.pulses is None:
            continue
        key = f"scanner_twin.protocols.{name}.pulses"
        if row.file is not None and row.pulses.shapes_file:
            raise ValueError(
                f"{key}: the pulses and offsets of a file protocol are those of the file"
            )
        if wrong := sorted(knob for knob, on in _beside(config, row).items() if on):
            raise ValueError(f"{key} is not simulated with scanner_twin.{wrong[0]}")
