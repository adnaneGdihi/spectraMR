"""Signal averages (NEX) of a protocol: ``averages`` whole scans, one after the other, whose k-space
is averaged. All data is SIMULATED.

The noise of independent repetitions averages to noise of ``1 / sqrt(averages)`` the size, which a
scanner of ``sqrt(averages)`` times the signal-to-noise gives in one simulation. That holds while
nothing else differs between them. With motion, a breathing or beating patient, a converter,
interference or an artefact every repetition is simulated: the patient goes on moving through all of them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import torch

from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_artefacts import add_artefacts
from spectramr.data.plane.datasets._scanner_twin_receive import differs

__all__ = ["Repeat", "averaged", "averaged_snr", "once"]


class Repeat(NamedTuple):
    """Repetition ``index`` of ``count``. ``seed`` draws what runs through all of them: the course of
    a motion, the periods of the body. ``kept``: the scans that are the same in each."""

    index: int
    count: int
    seed: int
    kept: dict[str, Any]

    def part_of(self, course: tuple[Any, ...]) -> tuple[Any, ...]:
        """This repetition's share of arrays that hold one row per excitation of all of them."""
        n = len(course[0]) // self.count
        return tuple(c[self.index * n : (self.index + 1) * n] for c in course)

    def later(self, physiology: Any, seq: Any) -> Any:
        """``physiology`` as this repetition finds it, after the earlier ones of ``seq``."""
        elapsed = self.index * float(seq.duration_s)

        def on(row: Any, period_s: float) -> Any:
            return replace(row, start=(row.start + elapsed / period_s) % 1.0)

        breath, beat = physiology.breathing, physiology.heartbeat
        return replace(
            physiology,
            breathing=breath and on(breath, breath.period_s),
            heartbeat=beat and on(beat, beat.rr_ms * 1e-3),
        )


def once(repeat: Repeat | None, name: str, make: Callable[[], Any]) -> Any:
    """``make()``, made for the first repetition only; ``repeat`` None: a single scan."""
    if repeat is None:
        return make()
    if name not in repeat.kept:
        repeat.kept[name] = make()
    return repeat.kept[name]


def averaged_snr(scanner: Any, averages: int) -> Any:
    """The library condition ``scanner`` with the noise of ``averages`` scans; None stays None."""
    if averages == 1 or scanner is None:
        return scanner
    return replace(scanner, snr0=scanner.snr0 * math.sqrt(averages))


def averaged(
    scan: Callable[..., Any], averages: int, condition: Any, lines: list[int], noise: int,
    *, moves: bool,
) -> Any:  # fmt: skip
    """The acquisition ``scan(condition, lines, noise seed)`` gives, artefacts included, averaged
    over ``averages`` repetitions. ``moves``: the patient breathes or beats during it."""
    errors = condition.errors
    varies = moves or condition.digitiser is not None or bool(condition.artefacts)
    varies |= errors is not None and errors.motion is not None
    varies |= differs(condition.receive)
    if averages == 1 or not varies:
        condition = condition._replace(scanner=averaged_snr(condition.scanner, averages))
        return add_artefacts(scan(condition, lines, noise), condition.artefacts, lines, noise)
    seeds = torch.randint(0, 2**62, (averages,), generator=generator_from_seed(noise)).tolist()
    kept: dict[str, Any] = {}
    total, applied = None, []
    for index, seed in enumerate(seeds):
        one = scan(condition._replace(repeat=Repeat(index, averages, noise, kept)), lines, seed)
        one = add_artefacts(one, condition.artefacts, lines, seed)
        applied += one.applied
        total = one.measured if total is None else total + one.measured
    return one._replace(measured=total / averages, noise_std=one.noise_std / math.sqrt(averages), applied=tuple(applied))
