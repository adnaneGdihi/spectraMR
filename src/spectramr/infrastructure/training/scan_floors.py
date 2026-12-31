"""What the library can play of each settings family: the shortest echo time at each b-value and
the shortest repetition beyond the echo (and inversion) time, found by asking the writer."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from spectramr.data.plane.datasets._scanner_twin_drawable import unplayable

from .scan_settings import Floors

__all__ = ["echoes_of", "measure_floors"]

#: Times are probed, and played, in tenths of a ms: the writer refuses values off its raster.
_PER_MS = 10


def _lowest(low: float, high: float, playable: Callable[[float], bool]) -> float | None:
    """The smallest playable raster value of ``[low, high]``, playability being monotone."""
    first, last = math.ceil(low * _PER_MS - 1e-7), math.floor(high * _PER_MS + 1e-7)
    if first > last or not playable(last / _PER_MS):
        return None
    if playable(first / _PER_MS):
        return first / _PER_MS
    while last - first > 1:
        middle = (first + last) // 2
        first, last = (first, middle) if playable(middle / _PER_MS) else (middle, last)
    return last / _PER_MS


def echoes_of(ranges: Any, chosen: Mapping[str, float]) -> list[float]:
    """The echo times a train of the values ``chosen`` has within ``ranges``; none for other scans."""
    if "echo_train" not in chosen:
        return []
    low, high = ranges.te_ms
    times = [round(k * chosen["echo_spacing_ms"], 4) for k in range(1, int(chosen["echo_train"]) + 1)]
    return [t for t in times if low - 1e-9 <= t <= high + 1e-9]


def _set_echo_floors(
    family: str, ranges: Any, echoes: list[float], playable: Callable[..., bool], refusal: list[str]
) -> Floors:
    """Of a scan whose repetition does not grow with its echo time: a train, or half a repetition."""
    fixed = {"te_ms": echoes[0]} if echoes else {}
    ti = ranges.ti_ms[0] if ranges.ti_ms else 0.0
    if ranges.flip_deg:
        fixed["flip_deg"] = ranges.flip_deg[1]
    if ti:
        fixed["ti_ms"] = ti
    found = _lowest(ti + 0.1, ranges.tr_ms[1], lambda v: playable(**fixed, tr_ms=v))
    if found is None or (ranges.te_ms and not echoes):
        raise ValueError(
            f"scan_agent.settings.families.{family}: no scan of a repetition of {ranges.tr_ms[1]} ms "
            f"and an echo time in {ranges.te_ms} ms can be played: {(refusal or ['none is asked'])[-1]}"
        )
    shortest = [echoes[0] if echoes else 0.0]
    if ti:
        return Floors([0.0], shortest, 0.0, found - ti + 2 / _PER_MS, -1.0)
    return Floors([0.0], shortest, found, per_te=-1.0)


def measure_floors(
    scanner: Any, anatomy: str, family: str, ranges: Any, chosen: Mapping[str, float] | None = None
) -> Floors:
    """``chosen``: the values taken of the settings ``ranges`` offers as lists. Raises when even the
    longest times of ``ranges`` cannot be played."""
    chosen = dict(chosen or {})
    matrix = chosen.get("matrix") or ranges.matrix or scanner.config.matrix
    asked = 0
    refusal: list[str] = []

    def playable(**values: float) -> bool:
        nonlocal asked
        asked += 1
        name = f"probe-{family}-{asked}"
        scanner.add_protocol(name, ranges.protocol(family, {**chosen, **values}))
        thick = chosen.get("slice_mm", 5.0)
        try:
            # Of an offered matrix the reference is played too, at the matrix of the targets.
            sizes = {matrix, scanner.config.matrix} if "matrix" in chosen else {matrix}
            whys = (unplayable(scanner, anatomy, name, thick, n) for n in sizes)
            refusal[:] = filter(None, [next(filter(None, whys), None)])
            return not refusal
        finally:
            scanner.drop_protocol(name)

    echoes = echoes_of(ranges, chosen)
    if "echo_train" in chosen or ranges.te_ms is None:
        return _set_echo_floors(family, ranges, echoes, playable, refusal)

    base: dict[str, float] = {"tr_ms": ranges.tr_ms[1]}
    if ranges.flip_deg:
        base["flip_deg"] = ranges.flip_deg[1]
    if ranges.ti_ms:
        base["ti_ms"] = ranges.ti_ms[0]
    low_b, high_b = ranges.b_value or (0.0, 0.0)
    grid = [low_b + (high_b - low_b) * k / 8 for k in range(9)] if high_b > low_b else [low_b]
    bs, tes = [], []
    for b in grid:
        extra = {"b_value": b} if ranges.b_value else {}
        te = _lowest(
            ranges.te_ms[0],
            ranges.te_ms[1],
            lambda v, extra=extra: playable(**base, **extra, te_ms=v),
        )
        if te is None:
            break
        bs.append(b)
        tes.append(te)
    if not bs:
        raise ValueError(
            f"scan_agent.settings.families.{family}: no echo time up to {ranges.te_ms[1]} ms and "
            f"repetition of {ranges.tr_ms[1]} ms can be played"
        )
    ti = ranges.ti_ms[0] if ranges.ti_ms else 0.0

    def shortest(te: float) -> float:
        found = _lowest(
            te + ti, ranges.tr_ms[1], lambda v: playable(**{**base, "te_ms": te, "tr_ms": v})
        )
        if found is None:
            raise ValueError(f"scan_agent.settings.families.{family}: tr_ms cannot be played")
        return found

    # Some sequences run on after the echo in proportion to it: fitted from both ends of te.
    near, far = tes[0], math.floor(ranges.te_ms[1] * _PER_MS + 1e-7) / _PER_MS
    first = shortest(near)
    per_te = max(0.0, (shortest(far) - first) / (far - near) - 1.0) if far > near else 0.0
    per_te = math.ceil(per_te * 100 - 1e-6) / 100
    margin = first - near * (1.0 + per_te) - ti + 2 / _PER_MS
    if ranges.ti_ms:
        return Floors(bs, tes, 0.0, margin, per_te)
    return Floors(bs, tes, margin, per_te=per_te)
