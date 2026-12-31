"""Free scan settings inside the limits: a family and fractions in ``[0, 1]`` to a protocol that
the scanner can play, within the relative SAR ceiling and the scan time left. The map is a
reparametrisation: every draw lands in the feasible box, so nothing is masked or clipped after it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

from spectramr.config.schemas.training.scan_settings import LEAST_B

from .scan_limits import largest_flip, shortest_tr

__all__ = ["PARAMS", "FamilyBox", "Floors", "setting"]

#: The order the fractions of one draw are read in.
PARAMS = ("averages", "b_value", "te_ms", "tr_ms", "flip_deg", "ti_ms")


class Floors(NamedTuple):
    """What the library can play, measured once per family."""

    b: Sequence[float]  #: ascending b-values
    te: Sequence[float]  #: shortest echo time at each
    tr_margin: float  #: shortest repetition minus echo time
    ti_margin: float = 0.0  #: shortest repetition minus echo and inversion time
    #: Repetition a longer echo time adds beyond itself, per ms; -1: it adds none, as in a train.
    per_te: float = 0.0

    def occupied(self, te: float) -> float:
        """What a repetition spends on the echo time ``te``."""
        return te * (1.0 + self.per_te)

    def te_floor(self, b: float) -> float:
        """The floor of the next measured b-value at or above ``b``: never too short."""
        for measured, te in zip(self.b, self.te, strict=True):
            if measured >= b - 1e-9:
                return te
        raise ValueError(f"b={b} is above the largest measured {self.b[-1]}")


class FamilyBox(NamedTuple):
    """The ranges of one family, and what its limits are computed from."""

    family: str
    ranges: Any  #: a ``ScanFamilySchema``
    floors: Floors
    lines: int  #: repetitions of one average: a phase-encode line each, or a train of them
    echoes: Sequence[float] = ()  #: the echo times of a train, ascending; else any time is one
    train: dict[str, float] | None = None  #: ``echo_train`` and ``refocus_deg`` of a train


def _between(low: float, high: float, fraction: float) -> float:
    """Geometric where the range is positive: short times get as much room as long ones."""
    if low <= 0:
        return low + (high - low) * fraction
    return low * (high / low) ** fraction


def _up(value: float) -> float:
    """The next tenth: times are played on the writer's raster."""
    return math.ceil(value * 10 - 1e-7) / 10


def _down(value: float, low: float) -> float:
    return max(_up(low), math.floor(value * 10 + 1e-7) / 10)


def setting(
    box: FamilyBox,
    fractions: Sequence[float],
    seconds_left: float,
    field_t: float,
    sar_max: float | None,
    pulse_ms: float,
) -> dict[str, float] | None:
    """The protocol values of one draw, or None when even the shortest scan does not fit."""
    ranges, floors = box.ranges, box.floors
    f = dict(zip(PARAMS, fractions, strict=True))
    flips = ranges.flip_deg
    te_range = ranges.te_ms or (0.0, 0.0)

    train = {**(box.train or {}), **({"ti_ms": ranges.ti_ms[0]} if ranges.ti_ms else {})}

    def heat(flip: float) -> float:
        """The repetition (ms) below which ``flip`` breaks the SAR ceiling."""
        if sar_max is None:
            return 0.0
        return shortest_tr(box.family, flip, field_t, sar_max, pulse_ms, **train)

    cold = math.ceil(heat(flips[0] if flips else 0.0) * 10) / 10
    ti_low = ranges.ti_ms[0] if ranges.ti_ms else 0.0

    def tr_low(te: float) -> float:
        busy = floors.occupied(te)
        inverted = ti_low + busy + floors.ti_margin if ranges.ti_ms else 0.0
        return _up(max(ranges.tr_ms[0], busy + floors.tr_margin, cold, inverted))

    b_range = ranges.b_value or (0.0, 0.0)
    te_shortest = max(te_range[0], floors.te_floor(b_range[0]))
    if te_shortest > te_range[1]:
        return None

    def cap(averages: int) -> float:
        left = seconds_left * 1e3 / (box.lines * averages)
        return math.floor(min(ranges.tr_ms[1], left) * 10 + 1e-7) / 10

    least, most = ranges.averages
    fitting = [n for n in range(least, most + 1) if tr_low(te_shortest) <= cap(n) + 1e-9]
    if not fitting:
        return None
    averages = fitting[min(len(fitting) - 1, int(f["averages"] * len(fitting)))]
    tr_cap = cap(averages)

    def fits(b: float) -> bool:
        te = max(te_range[0], floors.te_floor(b))
        return te <= te_range[1] and tr_low(te) <= tr_cap + 1e-9

    b_high = max([b_range[0], *(b for b in floors.b if b <= b_range[1] + 1e-9 and fits(b))])
    b = _down(b_range[0] + (b_high - b_range[0]) * f["b_value"], b_range[0])
    b = 0.0 if b < LEAST_B else b
    te_min = max(te_range[0], floors.te_floor(b))
    spare = tr_cap - floors.tr_margin
    if ranges.ti_ms:
        spare = min(spare, tr_cap - ti_low - floors.ti_margin)
    slope = 1.0 + floors.per_te
    te_max = max(te_min, min(te_range[1], spare / slope) if slope > 0 else te_range[1])
    te = _down(_between(te_min, te_max, f["te_ms"]), te_min)
    if box.echoes:
        te = box.echoes[min(len(box.echoes) - 1, int(f["te_ms"] * len(box.echoes)))]
    tr_min = tr_low(te)
    tr = _down(_between(tr_min, max(tr_min, tr_cap), f["tr_ms"]), tr_min)
    out = {"averages": averages, "tr_ms": tr, "te_ms": te}
    if ranges.te_ms is None:
        del out["te_ms"]
    if ranges.b_value:
        out["b_value"] = b
    if flips:
        high = flips[1]
        if sar_max is not None:
            high = min(high, largest_flip(tr, field_t, sar_max, pulse_ms, box.family))
        out["flip_deg"] = _down(
            flips[0] + (max(flips[0], high) - flips[0]) * f["flip_deg"], flips[0]
        )
    if ranges.ti_ms:
        ti_high = max(ti_low, min(ranges.ti_ms[1], tr - floors.occupied(te) - floors.ti_margin))
        out["ti_ms"] = _down(_between(ti_low, ti_high, f["ti_ms"]), ti_low)
    return out
