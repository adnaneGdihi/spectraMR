"""``data.scanner_twin.protocols.*.fat_suppression`` as a pulse in place of a share."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_trajectories import PLANAR

__all__ = ["ScannerTwinFatPulseSchema", "Share", "check_fat_pulse", "is_pulse"]

Share = Annotated[float, Field(ge=0, le=1)]


class ScannerTwinFatPulseSchema(BaseModel):
    """The library's ``FatPulse``: played on every cell, it leaves fat and takes water where the field
    is off. The defaults are the pulse of PyPulseq's spin-echo EPI example (10.21105/joss.01725)."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    flip_deg: float = Field(110.0, gt=0, description="Turn of fat on resonance.")
    pulse_ms: float = Field(8.0, gt=0, description="Length; at low field 8 ms also takes water.")
    offset_ppm: float = Field(-3.45, description="Centre of the pulse, from water.")
    bandwidth_hz: float | None = Field(
        None, gt=0, description="Unset: the distance of offset_ppm from water at the field."
    )
    delay_ms: float = Field(
        9.0, ge=0, description="From its end to the excitation, with the spoiler."
    )
    every_ms: float | None = Field(
        None, gt=0,
        description="Time between pulses, as from slice to slice of a multi-slice scan. Unset: one per "
        "excitation of the slice.",
    )  # fmt: skip

    @model_validator(mode="after")
    def playable(self) -> ScannerTwinFatPulseSchema:
        where = "scanner_twin.protocols: fat_suppression"
        if self.offset_ppm == 0:
            raise ValueError(f"{where}.offset_ppm: 0 is water")
        if self.every_ms is not None and self.every_ms < self.pulse_ms + self.delay_ms:
            raise ValueError(f"{where}.every_ms is shorter than the pulse and its delay")
        return self


def is_pulse(row: Any) -> bool:
    """Whether the protocol ``row`` plays a pulse."""
    return isinstance(row.fat_suppression, ScannerTwinFatPulseSchema)


def _too_short(row: Any) -> bool:
    """Whether a repetition that can be drawn leaves no room for the pulse; the library asks the played
    sequence, which has less."""
    if row.file is not None or row.family in PLANAR or row.tr_ms is None:  # no next excitation
        return False
    draw = row.draw
    tr_ms = draw.tr_ms[0] if draw and draw.tr_ms else row.tr_ms
    te_ms = draw.te_ms[1] if draw and draw.te_ms else row.te_ms or 0.0
    return tr_ms - te_ms < row.fat_suppression.pulse_ms + row.fat_suppression.delay_ms


def check_fat_spectrum(config: Any) -> None:
    """Refuse what draws or adds to the patient after its fat is split."""
    if not config.fat_spectrum:
        return
    slab = config.volume is not None
    beside = {
        "measured": config.measured is not None,
        "physiology": config.physiology is not None and not slab,
        "blood_flow": config.blood_flow is not None and slab,
    }
    if wrong := [name for name, on in beside.items() if on]:
        raise ValueError(f"scanner_twin.fat_spectrum is not simulated with {wrong[0]}")


def check_fat_pulse(config: Any) -> None:
    """Refuse a pulse in a sequence that inverts or has no room for it, and under a head that moves in the
    scan: the library takes the maps of the scanner's B0 and B1+ in one pose."""
    for name, row in config.protocols.items():
        if not is_pulse(row):
            continue
        where = f"scanner_twin.protocols.{name}.fat_suppression"
        if row.ti_ms is not None or "ti_ms" in row.sequence:
            raise ValueError(f"{where}: no pulse in a sequence that inverts; give a share")
        if _too_short(row):
            raise ValueError(
                f"{where}: the pulse and its delay do not fit between an echo and the next excitation; "
                "raise tr_ms or shorten pulse_ms or delay_ms"
            )
        moving = [n for n, s in config.scanners.items() if s.errors and s.errors.motion]
        if moving:
            raise ValueError(
                f"{where}: no pulse under scanners.{moving[0]}.errors.motion; give a share"
            )
        run = config.functional
        if run is not None and run.moves() and config.play_sum not in ("tissues", "cells"):
            raise ValueError(
                f"{where}: a pulse under a moving head needs play_sum: tissues or cells"
            )
