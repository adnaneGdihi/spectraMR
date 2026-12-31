"""``data.scanner_twin.physiology.navigator``: a gated scan that reads while the breath is out,
``spectramr_io.cine_navigator``. SIMULATED; window and error are ASSUMPTIONS."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.core.native_extension import extension_submodule

__all__ = ["ScannerTwinNavigatorSchema", "check_navigator"]

_KEY = "scanner_twin.physiology.navigator"


class ScannerTwinNavigatorSchema(BaseModel):
    """An echo before each beat measures how far the breath is in. Its time and its saturation are left out."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    window: float = Field(
        0.2,
        gt=0,
        le=1,
        description="The deepest breath that is read: 0 end-expiration, 1 end-inspiration.",
    )
    error: float = Field(
        0.0, ge=0, le=1, description="Standard deviation of the measured breath, on the same scale."
    )


def _open_share(window: float) -> float:
    """The share of a breath that is at most ``window`` deep, as the library breathes."""
    names = ("Breathing", "breathing_state")
    library = extension_submodule(f"data.{_KEY}", "patient_motion", names)
    times = (np.arange(1000) + 0.5) / 1000
    return float((library.breathing_state(times, library.Breathing(period_s=1.0)) <= window).mean())


def _missed_by(share: float, body: Any) -> str | None:
    """The rhythm in the ranges of ``body`` whose R waves always meet the same ``q`` places of a breath, too few to
    be sure of one in an open ``share`` of it; None without one."""
    low, high = (rr * 1e-3 / s for rr, s in zip(body.rr_ms, reversed(body.breath_s), strict=True))
    for q in range(1, math.ceil(1.0 / max(share, 1e-3))):
        if (breaths := math.ceil(low * q)) <= high * q:
            return (
                f"{q} beats to {breaths} breaths"
                if breaths > 1
                else (f"{q} beats to a breath" if q > 1 else "one beat to a breath")
            )
    return None


def check_navigator(config: Any) -> None:
    """Refuse a navigator that no gated scan reads, or one that would wait for ever."""
    body = config.physiology
    if body is None or (row := body.navigator) is None:
        return
    if not (body.breathing and body.heartbeat):
        raise ValueError(f"{_KEY} needs breathing: true and heartbeat: true")
    if config.cine is not None and config.cine.mode != "prospective":
        raise ValueError(f"{_KEY} is read by cine.mode: prospective, not by {config.cine.mode}")
    gated = [n for n, p in config.protocols.items() if p.ecg_gated]
    if not gated:
        raise ValueError(f"{_KEY} chooses among the beats of a gate; no protocol is ecg_gated")
    users = {a for a, names in config.protocol_of.items() if set(names) & set(gated)}
    held = [n for n in gated if config.protocols[n].breath_hold]
    if held or (held := sorted(a for a in users if not ANATOMIES[a].moves[0])):
        raise ValueError(f"{_KEY}: nobody breathes in {held}")
    if many := [n for n in gated if config.protocols[n].averages > 1]:
        raise ValueError(f"{_KEY} is not simulated over the averages of {many}")
    share = _open_share(row.window)
    if (beats := _missed_by(share, body)) is not None:
        raise ValueError(
            f"{_KEY}.window: {row.window:g} is open for {share:.0%} of a breath; a heart with {beats} may never beat "
            "in it, and breath_s and rr_ms allow that: widen the window, or narrow the ranges"
        )
