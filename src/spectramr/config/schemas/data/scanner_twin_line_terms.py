"""``data.scanner_twin.scanners.*.errors.line_terms``: errors that shift the k-space position of a readout
and turn the phase of all its samples alike."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_ask import ask

__all__ = ["FieldDriftSchema", "LineTermsSchema", "WarmingSchema", "check_errors", "check_line_terms"]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True, allow_inf_nan=False)
_KEY = "scanner_twin.scanners.*.errors.line_terms"
Axis = Literal["x", "y", "z"]


def _drifts(rate: float, settling: list[tuple[float, float]], name: str) -> None:
    if any(tau <= 0 for _, tau in settling):
        raise ValueError(f"{_KEY}.{name} needs positive times: {settling}")
    if not rate and not any(size for size, _ in settling):
        raise ValueError(f"{_KEY}.{name} changes nothing: give it a size or leave it out")


class FieldDriftSchema(BaseModel):
    """A drift of the static field during the scan, in Hz at ``t`` seconds after its first pulse."""

    model_config = _FROZEN

    hz_per_s: float = Field(0.0, description="Linear drift.")
    settling: list[tuple[float, float]] = Field(
        default_factory=list, description="(hz, tau_s) of terms hz (1 - exp(-t / tau_s))."
    )

    @model_validator(mode="after")
    def changes_something(self) -> FieldDriftSchema:
        _drifts(self.hz_per_s, self.settling, "field_drift")
        return self


class WarmingSchema(BaseModel):
    """A permanent magnet that warms during the scan, whose field falls with its temperature."""

    model_config = _FROZEN

    c_per_s: float = Field(0.0, description="Degrees per second.")
    settling_c: list[tuple[float, float]] = Field(
        default_factory=list, description="(degrees, tau_s) of terms that settle."
    )
    ppm_per_c: float = Field(-1400.0, description="Change of the field, that of NdFeB magnets.")

    @model_validator(mode="after")
    def changes_something(self) -> WarmingSchema:
        _drifts(self.c_per_s, self.settling_c, "warming")
        return self


class LineTermsSchema(BaseModel):
    """In the input alone. A slab of gradient echoes in closed form has them all; a spin echo of a slice
    in closed form has the drift."""

    model_config = _FROZEN

    eddy_cross: list[tuple[Axis, Axis, float, float]] = Field(
        default_factory=list,
        description="(from, to, amplitude, time constant in ms): the eddy current of a gradient axis "
        "on another.",
    )
    eddy_b0: list[tuple[Axis, float, float]] = Field(
        default_factory=list,
        description="(axis, mm, time constant in ms): the uniform field of an axis's eddy current, as "
        "if its isocentre lay that many mm away.",
    )
    field_drift: FieldDriftSchema | None = Field(None, description="Drift of the static field.")
    warming: WarmingSchema | None = Field(
        None, description="The drift of a permanent magnet that warms, instead of field_drift."
    )

    @model_validator(mode="after")
    def validate_terms(self) -> LineTermsSchema:
        if not (self.eddy or self.drifts):
            raise ValueError(f"{_KEY} is empty: give it a term or leave it out")
        if self.field_drift and self.warming:
            raise ValueError(f"{_KEY}: declare field_drift or warming, not both")
        if any(row[-1] <= 0 for row in (*self.eddy_cross, *self.eddy_b0)):
            raise ValueError(f"{_KEY}: eddy_cross and eddy_b0 need positive times")
        if any(source == to for source, to, *_ in self.eddy_cross):
            raise ValueError(f"{_KEY}.eddy_cross is between two axes; errors.eddy is of one")
        return self

    @property
    def eddy(self) -> bool:
        return any(row[-2] for row in (*self.eddy_cross, *self.eddy_b0))

    @property
    def drifts(self) -> bool:
        return self.field_drift is not None or self.warming is not None


def _check_slices(config: Any, scanner: Any, used: list[Any], key: str) -> None:
    """The scan of a slice serves a drift in the closed form of a spin echo."""
    unserved = {
        "another error, a slice_profile or concomitant fields of the scanner": scanner.played,
        "a protocol that is not a plain spin echo": not all(p.closed_form for p in used),
        "spin_physics": config.spin_physics is not None,
        "physiology": config.physiology is not None,
        "blood_flow": config.blood_flow is not None,
        "susceptibility_dephasing": config.susceptibility_dephasing,
        "implants": bool(config.implants),
    }
    if found := [name for name, on in unserved.items() if on]:
        raise ValueError(f"{key}: a drift during the scan of a slice is not simulated with {found}")


def check_errors(config: Any) -> None:
    """What the library refuses of the errors themselves."""
    for name, scanner in config.scanners.items():
        if scanner.errors is not None and any(scale := scanner.errors.gradient_scale_error):
            key = f"scanner_twin.scanners.{name}.errors.gradient_scale_error"
            ask(key, "scanner_errors", ("ScannerErrors",),
                lambda m, scale=scale: m.ScannerErrors(gradient_scale_error=scale))  # fmt: skip


def check_line_terms(config: Any) -> None:
    """Refuse what the library's closed forms do not serve with ``errors.line_terms``."""
    for name, scanner in config.scanners.items():
        if scanner.errors is None or (row := scanner.errors.line_terms) is None:
            continue
        key = f"scanner_twin.scanners.{name}.errors.line_terms"
        names = sorted({n for names in config.protocol_of.values() for n in names})
        used = [config.protocols[n] for n in names if n in config.protocols]
        if config.volume is None:
            _check_slices(config, scanner, used, key)
            if any(p.averaged for p in used):
                raise ValueError(f"{key}: a drift that goes on through averages is not simulated")
            continue
        if config.volume.imaging != "closed_form":
            raise ValueError(f"{key} needs volume.imaging: closed_form")
        for protocol in used:
            if protocol.family != "gradient_echo":
                raise ValueError(f"{key} is served for gradient_echo, not for {protocol.family}")
            if row.drifts and protocol.averaged:
                raise ValueError(f"{key}: a drift that goes on through averages is not simulated")
        if config.blood_flow is not None:
            raise ValueError(f"{key} is not simulated with blood_flow")
        if row.eddy_cross and scanner.concomitant:
            raise ValueError(f"{key}.eddy_cross is not simulated with concomitant")
