"""The settings a family offers as lists of values (matrix, dwell time, slice, echo train): every
combination that the library can play is a variant with floors and ranges of its own, and the policy's
fractions pick among those that fit the time left. Nothing is clipped. SIMULATED data.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Any, NamedTuple

from spectramr.config.schemas.training.scan_settings import CHOICES

from .scan_floors import echoes_of, measure_floors
from .scan_limits import excitations
from .scan_settings import PARAMS, FamilyBox, setting

__all__ = ["FamilyOffers", "Variant"]

logger = logging.getLogger(__name__)


class _Played(NamedTuple):
    """One combination of the offered values, and what the library can play of it."""

    chosen: dict[str, float]
    floors: Any


class Variant(NamedTuple):
    """A combination on one scanner, whose sampling sets the lines."""

    chosen: dict[str, float]
    box: FamilyBox
    matrix: int
    lines: list[int]

    @property
    def key(self) -> tuple:
        return tuple(sorted(self.chosen.items()))


def _names_of(families: dict[str, Any]) -> tuple[str, ...]:
    """The settings of a policy: those every arm has, then the lists its families offer."""
    offered = {name for ranges in families.values() for name in ranges.offered}
    return (*PARAMS, *(name for name in CHOICES if name in offered))


def _playable(scanner: Any, anatomy: str, family: str, ranges: Any) -> list[_Played]:
    """The combinations of the offered values that can be played. A value that is in none of them
    raises, by name."""
    offered = ranges.offered
    if not offered:
        return [_Played({}, measure_floors(scanner, anatomy, family, ranges))]
    if too_fine := [m for m in offered.get("matrix", ()) if m > scanner.config.matrix]:
        raise ValueError(
            f"scan_agent.settings.families.{family}.matrix {too_fine} is finer than the targets, "
            f"whose matrix is {scanner.config.matrix}"
        )
    found, refused = [], {}
    for values in itertools.product(*offered.values()):
        chosen = dict(zip(offered, values, strict=True))
        try:
            found.append(_Played(chosen, measure_floors(scanner, anatomy, family, ranges, chosen)))
        except ValueError as exc:
            refused[values] = str(exc)
    for name, values in offered.items():
        if never := [v for v in values if all(p.chosen[name] != v for p in found)]:
            why = next(text for row, text in refused.items() if never[0] in row)
            raise ValueError(
                f"scan_agent.settings.families.{family}.{name} {never} cannot be played with any of "
                f"the other values offered: {why}"
            )
    if refused:
        logger.info("[scan_agent] %s: %d of %d combinations of %s cannot be played and are not offered",
                    family, len(refused), len(refused) + len(found), list(offered))  # fmt: skip
    return found


def _variants_of(
    family: str, ranges: Any, played: Sequence[_Played], matrix: int,
    lines_of: Callable[[int], list[int]],
) -> list[Variant]:  # fmt: skip
    """The ``played`` combinations on a scanner that samples ``lines_of(matrix)``."""
    out = []
    for chosen, floors in played:
        own = int(chosen.get("matrix") or ranges.matrix or matrix)
        lines = lines_of(own)
        shot = SimpleNamespace(family=family, echo_train=chosen.get("echo_train"))
        train = {k: chosen[k] for k in ("echo_train", "refocus_deg") if k in chosen}
        box = FamilyBox(
            family, ranges, floors, excitations(shot, len(lines)), echoes_of(ranges, chosen), train
        )
        out.append(Variant(chosen, box, own, lines))
    return out


def _pick(
    variants: Sequence[Variant], names: Sequence[str], fractions: Sequence[float],
    left: float, field_t: float, sar_max: float | None, pulse_ms: float,
) -> dict[str, float] | None:  # fmt: skip
    """The protocol values of one draw, one fraction for each of ``names``; None when no scan fits."""
    limits = (left, field_t, sar_max, pulse_ms)
    if len(variants) > 1:
        none = [0.0] * len(PARAMS)
        variants = [v for v in variants if setting(v.box, none, *limits) is not None]
        if not variants:
            return None
    for name, u in zip(names[len(PARAMS) :], fractions[len(PARAMS) :], strict=True):
        if offered := sorted({v.chosen[name] for v in variants if name in v.chosen}):
            value = offered[min(len(offered) - 1, int(u * len(offered)))]
            variants = [v for v in variants if v.chosen.get(name) == value]
    values = setting(variants[0].box, fractions[: len(PARAMS)], *limits)
    return None if values is None else {**values, **variants[0].chosen}


class FamilyOffers:
    """What the policy may set of each family on each scanner of ``menu``."""

    def __init__(self, menu: Any, ranges: dict[str, Any]) -> None:
        self.menu, self.ranges = menu, ranges
        #: The settings the fractions of a draw stand for, in order.
        self.names = _names_of(ranges)
        self.played = {
            f: _playable(menu.scanner, menu.anatomy, f, row) for f, row in ranges.items()
        }

        def sampled(preset: str, family: str, matrix: int) -> list[int]:
            return menu.scanner.conditions(preset, menu.seed("lines", preset, family), matrix)[2]

        self.variants = {
            (p, f): _variants_of(f, r, self.played[f], menu.config.matrix, partial(sampled, p, f))
            for p in menu.config.scanners
            for f, r in ranges.items()
        }

    def values(self, family: str, preset: str, fractions: list[float], left: float) -> dict | None:
        """The protocol values of one draw with ``left`` seconds to go; None when no scan fits."""
        limits = self.menu.limits
        return _pick(
            self.variants[preset, family], self.names, fractions, left,
            self.menu.scanner.field_t(preset), limits.sar_max, limits.pulse_ms,
        )  # fmt: skip

    def variant(self, preset: str, family: str, values: dict[str, float]) -> Variant:
        """The combination of offered values that ``values`` were drawn in."""
        return next(
            v
            for v in self.variants[preset, family]
            if all(values.get(name) == value for name, value in v.chosen.items())
        )

    def moving(self) -> list[list[bool]]:
        """``[families][names]``: the settings that the draw of a family moves."""

        def moves(ranges: Any, name: str) -> bool:
            if name not in PARAMS:
                return len(ranges.offered.get(name, ())) > 1
            pair = getattr(ranges, name)
            return pair is not None and pair[1] > pair[0]

        return [[moves(row, name) for name in self.names] for row in self.ranges.values()]

    def coarser(self, family: str) -> bool:
        """Whether a scan of ``family`` may acquire another matrix than the targets'."""
        rows = self.variants[self.menu.default_preset, family]
        return any(v.matrix != self.menu.config.matrix for v in rows)

    def describe(self) -> dict[str, Any]:
        """For provenance: the floors and lines of every combination."""
        floors, lines = {}, {}
        for f, played in self.played.items():
            rows = [{"values": p.chosen, **p.floors._asdict()} for p in played]
            floors[f] = rows if self.ranges[f].offered else played[0].floors._asdict()
        for (p, f), row in self.variants.items():
            for v in row:
                key = f"{p}/{f}/{v.matrix}" if "matrix" in v.chosen else f"{p}/{f}"
                lines[key] = len(v.lines)
        return {"floors": floors, "lines": lines}
