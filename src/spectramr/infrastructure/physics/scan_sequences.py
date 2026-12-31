"""From stated or predicted settings of a scan to a sequence that can be played.

A scan-world model answers "how was this image taken" with numbers that no scanner can play exactly: the
gradients have a raster, an echo train has whole echoes. :func:`playable` finds the nearest sequence of the
simulator's library and says what it had to change.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from spectramr_io.sequence_library import parsed_sequence

from spectramr.infrastructure.physics.differentiable_scan import NotPlayableError

__all__ = ["Playable", "playable"]

#: Raster of the block starts, and of an echo spacing, both ms.
_RASTER, _SPACING_RASTER = 0.01, 0.02
#: Echo spacing aimed at, ms: the shortest that fits a readout of 256 samples of 20 us with its crushers.
_SPACING = 12.0
#: Below this angle (degrees) a scan without an echo train is a spoiled gradient echo.
_SPIN_ECHO_FLIP = 80.0
#: b value (s/mm^2) that the imaging gradients of a scan have by themselves; above it is a weighting.
_IMAGING_B = 10.0
#: Families a session file may state that the library plays without a diffusion weighting.
_STATED = ("spin_echo", "fast_spin_echo", "inversion_recovery", "gradient_echo")


@dataclass(frozen=True)
class Playable:
    """A parsed ``sequence`` of ``family``, and the settings that are ``played`` under the names asked for."""

    family: str
    played: Mapping[str, float]
    sequence: Any


def _dummies(tr_ms: float, flip: float = 0.0) -> int:
    """Repetitions before the first line after which fluid (T1 of 4.5 s) has settled to 1e-3, where the
    transmit field gives 0.8 of the angle (0: whatever the pulses do): a scan that was measured had settled."""
    kept = -math.log(max(math.cos(math.radians(0.8 * flip)), 1e-3))
    return math.ceil(math.log(1e4) / (tr_ms / 4500.0 + kept))


def _on(value: float, step: float) -> float:
    return round(round(value / step) * step, 6)


def _train(lines: int, asked: float) -> int:
    """The divisor of ``lines`` nearest ``asked`` by ratio."""
    whole = [n for n in range(1, lines + 1) if lines % n == 0]
    return min(whole, key=lambda n: abs(math.log(n / max(asked, 1.0))))


def playable(
    settings: Mapping[str, Any], *, matrix: tuple[int, int], fov_mm: tuple[float, float],
    slice_mm: float, dwell_us: float = 20.0,
) -> Playable:  # fmt: skip
    """The sequence nearest ``settings``: ``TR_ms``, ``TE_ms``, ``FA_deg`` and, where not zero, ``TI_ms`` and
    ``echo_train``. A ``family`` that is stated is kept; without one the flip angle tells a gradient echo, and
    the angle of the others is played as 90 degrees. Settings no sequence of the library can play are refused as :class:`NotPlayableError` with the library's reason."""
    if absent := sorted({"TR_ms", "TE_ms", "FA_deg"} - set(settings)):
        raise ValueError(f"the settings {absent} of the scan are missing")
    if (settings.get("b_s_per_mm2") or 0.0) > _IMAGING_B:
        raise NotPlayableError(
            "a diffusion-weighted scan is an echo-planar one, which is not fitted here"
        )
    tr, te = _on(settings["TR_ms"], _RASTER), _on(settings["TE_ms"], _RASTER)
    ti, flip = settings.get("TI_ms") or 0.0, settings["FA_deg"]
    train = settings.get("echo_train")
    stated = settings.get("family")
    if stated is not None and stated not in _STATED:
        raise NotPlayableError(f"a scan of the family {stated!r} is not of {_STATED}")
    needed = {"inversion_recovery": ("TI_ms", ti), "fast_spin_echo": ("echo_train", train)}
    if stated in needed and not needed[stated][1]:
        raise ValueError(f"the scan is a {stated}, and its {needed[stated][0]} is not stated")
    if stated in ("spin_echo", "gradient_echo") and ti:
        raise ValueError(f"the scan is a {stated}, and a TI_ms of {ti:g} is stated")
    prepared = (train or 1.0) >= 1.5 or bool(ti)
    gradient = stated == "gradient_echo" if stated else not prepared and flip < _SPIN_ECHO_FLIP
    if gradient and prepared:
        raise NotPlayableError(
            "a gradient echo with an echo train or an inversion is not in the library"
        )
    if stated and not gradient and abs(flip - 90.0) > 1.0:
        raise NotPlayableError(
            f"the {stated} of the library excites by 90 degrees, not by {flip:g}"
        )
    played = {"TR_ms": tr, "TE_ms": te, "FA_deg": flip}
    options: dict[str, Any] = {"tr_ms": tr, "te_ms": te}
    if prepared:
        family = "fast_spin_echo"
        echoes = _train(matrix[0], train or 1.0)
        at = min(max(round(te / _SPACING), 1), echoes)
        spacing = _on(te / at, _SPACING_RASTER)
        options |= {
            "echo_train": echoes,
            "echo_spacing_ms": spacing,
            "te_ms": _on(at * spacing, _RASTER),
            "dummies": _dummies(tr),
        }
        played |= {"TE_ms": options["te_ms"], "FA_deg": 90.0, "echo_train": float(echoes)}
        if ti:
            options["ti_ms"] = played["TI_ms"] = _on(ti, _RASTER)
    elif gradient:
        family = "gradient_echo"
        options |= {"flip_deg": flip, "dummies": _dummies(tr, flip)}
    else:
        family = "spin_echo"
        options["dummies"] = _dummies(tr, 90.0)
        played["FA_deg"] = 90.0
    try:
        sequence = parsed_sequence(
            family, ideal_spoiling=True, matrix=matrix, fov_mm=fov_mm, slice_mm=slice_mm, dwell_us=dwell_us,
            **options,
        )  # fmt: skip
    except ValueError as exc:
        raise NotPlayableError(str(exc)) from exc
    return Playable(family, played, sequence)
