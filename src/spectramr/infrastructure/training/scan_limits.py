"""What a scan costs and whether a patient may have it: scan time, relative SAR and the order of
contrast agent. The environment turns these into its action mask; the policy does not learn them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, NamedTuple

from spectramr.config.schemas.data.scanner_twin_trajectories import PLANAR

__all__ = ["FLIPS", "excitations", "largest_flip", "relative_sar", "scan_seconds", "shortest_tr"]

#: Family to the flip angles (degrees) of one repetition.
FLIPS: dict[str, Callable[[Any], list[float]]] = {
    "spin_echo": lambda p: [90.0, 180.0],
    "gradient_echo": lambda p: [p.flip_deg],
    "balanced_ssfp": lambda p: [p.flip_deg],
    "inversion_recovery": lambda p: [180.0, 90.0, 180.0],
    "fast_spin_echo": lambda p: [
        90.0,
        *(
            p.refocus_deg
            if isinstance(p.refocus_deg, list)
            else [p.refocus_deg or 180.0] * p.echo_train
        ),
        *([180.0] if p.ti_ms else []),
    ],
    "echo_planar": lambda p: [p.flip_deg or 90.0],
    "spin_echo_planar": lambda p: [p.flip_deg or 90.0, 180.0],
    "phase_contrast": lambda p: [p.flip_deg],
}


def excitations(protocol: Any, lines: int) -> int:
    """Repetitions that acquire ``lines`` phase-encode lines; an echo-planar one reads them all."""
    if protocol.family in PLANAR:
        return 1
    return math.ceil(lines / (protocol.echo_train or 1))


def scan_seconds(protocol: Any, lines: int, nex: int = 1) -> float:
    """Repetition time times the excitations times the averages; dummies are not counted."""
    if protocol.tr_ms is None:
        raise ValueError("a menu row needs tr_ms: a file protocol has no declared scan time")
    return protocol.tr_ms * 1e-3 * excitations(protocol, lines) * nex * protocol.averages


def relative_sar(protocol: Any, field_t: float, pulse_ms: float) -> float:
    """``B0^2 sum(flip^2 / pulse duration) / TR``, flip in radians. Relative, not W/kg."""
    if protocol.file is not None:
        raise ValueError(
            "scan_agent.limits.sar_max: the flip angles of a file protocol are unknown"
        )
    energy = sum(math.radians(a) ** 2 for a in FLIPS[protocol.family](protocol)) / (pulse_ms * 1e-3)
    return field_t**2 * energy / (protocol.tr_ms * 1e-3)


class _Angles(NamedTuple):
    flip_deg: float
    refocus_deg: float | None = None
    echo_train: int = 1
    ti_ms: float | None = None


def shortest_tr(
    family: str, flip_deg: float, field_t: float, sar_max: float, pulse_ms: float, **train: Any
) -> float:
    """The repetition (ms) below which ``family`` at ``flip_deg`` breaks the relative SAR ceiling.
    ``train``: the echo train, refocusing angle and inversion time of a fast spin echo."""
    energy = sum(math.radians(a) ** 2 for a in FLIPS[family](_Angles(flip_deg, **train)))
    return field_t**2 * energy / (pulse_ms * 1e-3) / sar_max * 1e3


def largest_flip(
    tr_ms: float, field_t: float, sar_max: float, pulse_ms: float, family: str = "gradient_echo"
) -> float:
    """The excitation angle (degrees) with which a repetition of ``family`` meets the ceiling at
    ``tr_ms``, beside its other pulses."""
    none = 1e-9  # not 0, which an echo-planar scan reads as its default
    others = sum(math.radians(a) ** 2 for a in FLIPS[family](_Angles(none))) - math.radians(none) ** 2
    left = max(0.0, sar_max * tr_ms * pulse_ms * 1e-6 - others * field_t**2)
    return math.degrees(math.sqrt(left)) / field_t
