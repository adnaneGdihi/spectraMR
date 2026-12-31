"""``data.scanner_twin.scanners.*.receive``: what the receiver of a scanner adds to the input scan and never
to the target: the band of its coil and filter, interference, and an echo beside the centre of k-space."""

from __future__ import annotations

from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_ask import ask
from spectramr.config.schemas.data.scanner_twin_coils import coil_count
from spectramr.config.schemas.data.scanner_twin_draw import within

__all__ = [
    "EchoErrorSchema", "InterferenceSchema", "MainsSchema", "ReceiveBandSchema", "ReceiveSchema",
    "Received", "SpikesSchema", "ToneSchema", "check_receive", "check_receive_draw",
    "received_of",
]  # fmt: skip

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True, allow_inf_nan=False)
_KEY = "scanner_twin.scanners.*.receive"
_COILS = "[real, imaginary] coupling into each coil; unset: 1 for all."
Factors = list[tuple[float, float]]


class ReceiveBandSchema(BaseModel):
    """The response of the coil and of the receiver's filter over the frequencies of a readout."""

    model_config = _FROZEN

    coil_q: float | None = Field(
        None, description="Loaded quality of the coil; unset: a coil without a resonance."
    )
    detuning_hz: float = Field(0.0, description="Resonance of the coil from the carrier.")
    filter_hz: float | None = Field(
        None, description="Full width at half power of the filter; unset: no filter."
    )
    filter_order: int = Field(4, description="Steepness of the filter (Butterworth), 1 to 20.")
    signal: bool = Field(
        False,
        description="Put the response on the signal too, which shades the image along the readout. "
        "Off: it colours the noise alone.",
    )


class ToneSchema(BaseModel):
    """One interfering tone."""

    model_config = _FROZEN

    frequency_hz: float = Field(description="Frequency from the carrier.")
    strength: float = Field(description="Amplitude over the rms noise of a sample.")
    drift_hz_per_s: float = Field(0.0, description="Drift of the frequency.")
    phase: Literal["scan", "shot"] = Field(
        "scan", description="scan: one phase through the scan; shot: one per excitation."
    )
    coils: Factors | None = Field(None, description=_COILS)


class MainsSchema(BaseModel):
    """A carrier that the mains modulate: a comb of tones, ``mains_hz`` apart."""

    model_config = _FROZEN

    centre_hz: float = Field(description="Frequency of the middle tone from the carrier.")
    strength: float = Field(description="Its amplitude over the rms noise of a sample.")
    mains_hz: float = Field(50.0, description="Distance of two tones.")
    harmonics: int = Field(3, description="Tones on either side of the middle one.")
    decay: float = Field(0.5, description="Strength of each tone over the one before it.")
    drift_hz_per_s: float = Field(0.0, description="Drift of the frequencies.")
    phase: Literal["scan", "shot"] = Field("scan", description="As that of a tone.")
    coils: Factors | None = Field(None, description=_COILS)


class SpikesSchema(BaseModel):
    """Discharges, each of which falls in one sample."""

    model_config = _FROZEN

    per_second: float = Field(description="Mean number per second of open receiver.")
    strength: float = Field(description="Amplitude over the rms noise of a sample.")
    coils: Factors | None = Field(None, description=_COILS)


class InterferenceSchema(BaseModel):
    """Signals from outside the patient, by the clock of the scan. Their phases and places are drawn
    from the seed of the scan's noise."""

    model_config = _FROZEN

    lines: list[ToneSchema] = Field(default_factory=list, description="Tones.")
    mains: MainsSchema | None = Field(None, description="Tones that the mains modulate.")
    spikes: SpikesSchema | None = Field(None, description="Discharges.")

    @model_validator(mode="after")
    def some(self) -> InterferenceSchema:
        if not (self.lines or self.mains or self.spikes):
            raise ValueError(f"{_KEY}.interference is empty: give lines, mains or spikes")
        return self


class EchoErrorSchema(BaseModel):
    """An echo that is not in the centre of k-space, and a phase that nobody knows."""

    model_config = _FROZEN

    shift: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0),
        description="Samples by which the echo comes late along x, y and z, in steps 1 / fov of the "
        "k-space; z with item: volume alone.",
    )
    random_phase: Literal["scan", "repeat"] | None = Field(
        None,
        description="scan: one phase drawn per scan. repeat: one per average and per repeated "
        "reading of a line. Unset: none.",
    )

    @model_validator(mode="after")
    def some(self) -> EchoErrorSchema:
        if not any(self.shift) and self.random_phase is None:
            raise ValueError(f"{_KEY}.echo changes nothing: give a shift or random_phase")
        return self


class ReceiveSchema(BaseModel):
    """In the input alone."""

    model_config = _FROZEN

    band: ReceiveBandSchema | None = Field(None, description="Band of the coil and the filter.")
    interference: InterferenceSchema | None = Field(None, description="Tones and spikes.")
    echo: EchoErrorSchema | None = Field(None, description="Place and phase of the echo.")

    @model_validator(mode="after")
    def some(self) -> ReceiveSchema:
        if not (self.band or self.interference or self.echo):
            raise ValueError(f"{_KEY} is empty: give band, interference or echo")
        return self


class Received(NamedTuple):
    """The library's ``ReceiveBand``, ``Interference`` and ``EchoError`` of a block, or None each. Their
    seeds are 0: a scan sets its own."""

    band: Any
    interference: Any
    echo: Any


def _interference(library: Any, row: InterferenceSchema) -> Any:
    lines = [library.InterferenceLine(**tone.model_dump()) for tone in row.lines]
    if row.mains is not None:
        given = row.mains.model_dump()
        lines += library.mains_lines(given.pop("centre_hz"), given.pop("strength"), **given)
    spikes = row.spikes and library.Spikes(**row.spikes.model_dump())
    return library.Interference(0, tuple(lines), spikes)


def received_of(row: ReceiveSchema, key: str = _KEY) -> Received:
    """``row`` as the library takes it; what it refuses is raised under ``key``."""
    band = interference = echo = None
    if row.band is not None:
        band = ask(
            f"{key}.band", "receive_band", ("ReceiveBand",),
            lambda m: m.ReceiveBand(**row.band.model_dump()),
        )  # fmt: skip
    if row.interference is not None:
        names = ("Interference", "InterferenceLine", "Spikes", "mains_lines")
        interference = ask(
            f"{key}.interference",
            "interference",
            names,
            lambda m: _interference(m, row.interference),
        )
    if row.echo is not None:
        phase = row.echo.random_phase
        echo = ask(
            f"{key}.echo", "echo_error", ("EchoError",),
            lambda m: m.EchoError(row.echo.shift, None if phase is None else 0, phase == "repeat"),
        )  # fmt: skip
    return Received(band, interference, echo)


def _check_coils(key: str, interference: Any, coils: int) -> None:
    for source in (*interference.lines, interference.spikes):
        if source is not None and source.coils is not None and len(source.coils) != coils:
            raise ValueError(f"{key}: coils needs {coils} factors, one a coil of the scanner")


def _check_heard(config: Any, key: str, scanner: Any, lines: Any) -> None:
    """The library refuses a tone that no sample hears, in the scan of the item that draws it."""
    reach = (scanner.draw and scanner.draw.interference_shift_hz) or (0.0, 0.0)
    for name, row in config.protocols.items():
        half = 0.5e6 / row.dwell_us
        if row.file is None and any(
            max(abs(line.frequency_hz + s) for s in reach) > half for line in lines
        ):
            raise ValueError(
                f"{key}: a tone lies outside the receive band of +-{half:g} Hz that the dwell_us of "
                f"protocols.{name} gives"
            )


def check_receive_draw(preset: Any) -> None:
    """What the ranges of the receiver and of the gradients' strength scale is declared."""
    key, draw, row, errors = (
        "scanner_twin.scanners.*.draw",
        preset.draw,
        preset.receive,
        preset.errors,
    )
    if draw is None:
        return
    band, interference, echo = (row.band, row.interference, row.echo) if row else (None,) * 3
    tones = interference is not None and bool(interference.lines or interference.mains)
    needs = {
        "coil_q": ("receive.band.coil_q", band is not None and band.coil_q is not None),
        "interference_factor": ("receive.interference", interference is not None),
        "interference_shift_hz": ("receive.interference.lines or mains", tones),
        "echo_shift_factor": ("receive.echo.shift", echo is not None and any(echo.shift)),
        "gradient_scale_factor": (
            "errors.gradient_scale_error", errors is not None and any(errors.gradient_scale_error),
        ),
    }  # fmt: skip
    for name, (what, declared) in needs.items():
        if getattr(draw, name) is not None and not declared:
            raise ValueError(f"{key}.{name} needs {what} to draw from")
    if draw.coil_q is not None:
        within(f"{key}.coil_q", band.coil_q, draw.coil_q)


def check_receive(config: Any) -> None:
    """Refuse a receiver that the library or the scans of ``config`` have no use for."""
    for name, scanner in config.scanners.items():
        if (row := scanner.receive) is None:
            continue
        key = f"scanner_twin.scanners.{name}.receive"
        found = received_of(row, key)
        if found.interference is not None:
            _check_coils(f"{key}.interference", found.interference, coil_count(config, name))
            _check_heard(config, f"{key}.interference", scanner, found.interference.lines)
        if row.echo is not None and row.echo.shift[2] and config.item != "volume":
            raise ValueError(
                f"{key}.echo.shift along z is read by item: volume, not by {config.item}"
            )
        if row.echo is not None and config.physiology is not None:
            raise ValueError(f"{key}.echo is not simulated with physiology")
        if row.band is not None and any(p.target_averages for p in config.protocols.values()):
            raise ValueError(
                f"{key}.band colours the noise of the input; that of target_averages stays white"
            )
