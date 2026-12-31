"""``data.scanner_twin.sequence_limits``: what a sequence may ask of the nerves and of the RF field."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_options import changed

__all__ = ["SafeAxisSchema", "SequenceLimitsSchema"]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True, allow_inf_nan=False)
_KEY = "scanner_twin.sequence_limits"


class SafeAxisSchema(BaseModel):
    """The SAFE parameters of one gradient axis; those of a real coil are its owner's to give."""

    model_config = _FROZEN

    tau_ms: tuple[float, float, float]
    weights: tuple[float, float, float] = Field(description="Their sum is 1.")
    stim_limit_t_m_s: float = Field(gt=0)
    g_scale: float = Field(gt=0)


class SequenceLimitsSchema(BaseModel):
    """Research estimates, not a safety check: a sequence within them is not cleared for use on people."""

    model_config = _FROZEN

    pns_percent: float | None = Field(
        None, gt=0, description="Nerve stimulation, in percent of the limit of the model."
    )
    b1rms_ut: float | None = Field(
        None, gt=0, description="Root mean square of B1+ over the worst window_s, in uT."
    )
    b1_ut: float | None = Field(None, gt=0, description="Peak of B1+, in uT.")
    window_s: float = Field(10.0, gt=0)
    reach_m: float = Field(
        0.3, gt=0, description="IEC model: distance from the isocentre at which dB/dt is taken."
    )
    mode: Literal["normal", "first_level"] = Field("normal", description="IEC model: its limit.")
    hardware: dict[Literal["x", "y", "z"], SafeAxisSchema] | None = Field(
        None, description="The SAFE model of this gradient coil in the place of the IEC one."
    )

    @model_validator(mode="after")
    def read(self) -> SequenceLimitsSchema:
        if self.pns_percent is self.b1rms_ut is self.b1_ut is None:
            raise ValueError(f"{_KEY} limits nothing: set pns_percent, b1rms_ut or b1_ut")
        given = set(changed(self, ("window_s", "reach_m", "mode", "hardware")))
        unread = given & ({"reach_m", "mode"} if self.hardware else set())
        unread |= given & {"reach_m", "mode", "hardware"} if self.pns_percent is None else set()
        unread |= given & {"window_s"} if self.b1rms_ut is None else set()
        if unread:
            raise ValueError(f"{_KEY} does not read {sorted(unread)} beside what is set")
        if self.hardware is not None and set(self.hardware) != {"x", "y", "z"}:
            raise ValueError(f"{_KEY}.hardware needs x, y and z")
        return self
