"""Every family of a settings policy is played once at the hard ends of its ranges, before training.

A scanner with errors is played state by state, and the library refuses a scan of too many states or
one it cannot sum accurately enough. How many a setting needs follows from the errors and the
tissues, so the ranges are tried with the largest errors the config draws. The states grow as TR
falls: only the shortest TR is tried, with every end of the other settings. These are samples: a
setting between the ends is not proven.
"""

from __future__ import annotations

import itertools
from typing import Any

from spectramr.data.plane.datasets._scanner_twin_averages import Repeat
from spectramr.data.plane.datasets._scanner_twin_conditions import largest_errors
from spectramr.data.plane.datasets._scanner_twin_limits import within_limits

from .scan_settings import PARAMS

__all__ = ["require_played", "require_within"]


def _settings(env: Any, family: str, preset: str) -> list[dict[str, float]]:
    """The settings of ``family`` at its shortest TR; the flip angle has a middle too. Of the values
    offered as lists, all the first or all the last."""
    f = env.families.index(family)
    free = [bool(v) for v in env.used_params[f].tolist()]
    ends = {"tr_ms": (0.0,), "flip_deg": (0.0, 0.5, 1.0)}
    n = len(PARAMS)
    axes = [ends.get(p, (0.0, 1.0)) if on else (0.0,) for p, on in zip(PARAMS, free[:n], strict=True)]
    lists = [[u] * len(free[n:]) for u in ((0.0, 1.0) if any(free[n:]) else (0.0,))]
    out = [
        env.values(family, preset, [*at, *rest], 1e9)
        for at in itertools.product(*axes)
        for rest in lists
    ]
    return [v for i, v in enumerate(out) if v is not None and v not in out[:i]]


def require_within(env: Any) -> None:
    """Refuse ranges whose hard ends are beyond ``data.scanner_twin.sequence_limits``."""
    menu = env.menu
    if menu.config.sequence_limits is None:
        return
    for preset, family in itertools.product(menu.presets, env.families):
        for values in _settings(env, family, preset):
            name = env._write(family, values)
            try:
                within_limits(menu.scanner, menu.anatomy, name, env.slices.get(name, 5.0))
            except ValueError as exc:
                raise ValueError(
                    f"scan_agent.settings.families.{family}: {values}: {exc}, or narrow its ranges"
                ) from exc


def require_played(env: Any) -> int:
    """How many scans were tried. Raises with the setting that a scanner with errors cannot play."""
    menu, tried = env.menu, 0
    kinds = itertools.cycle(menu.config.patients)  # the states depend on the errors, not on them
    for preset in menu.presets:
        row = menu.config.scanners[preset]
        if not row.played:
            continue
        errors = largest_errors(row.errors, menu.anatomy)
        for family in env.families:
            for values, kind in zip(_settings(env, family, preset), kinds, strict=False):
                maps, condition = env._scene(("train", kind, 0), preset)
                name, noise = env._write(family, values), menu.seed("noise", family, 0)
                hard = condition._replace(errors=errors, repeat=Repeat(0, 1, noise, {}))
                lines, maps = env.offers.variant(preset, family, values).lines, env.sliced(maps, name)
                try:
                    menu.scanner.acquire(menu.anatomy, name, maps, hard, lines, noise)
                except ValueError as exc:
                    raise ValueError(
                        f"scan_agent.settings.families.{family}: {values} cannot be played on "
                        f"scanner {preset!r} with its largest errors ({kind}): {exc}. Narrow the "
                        "ranges of the family, or the errors of the scanner"
                    ) from exc
                tried += 1
    return tried
