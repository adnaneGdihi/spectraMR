"""Where the wire loops of an item lie: the drawn turn and shift of the array. All data is SIMULATED."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

__all__ = ["posed"]


def posed(loop: Any, coils: Any) -> Any:
    """``loop`` turned about z and shifted as the drawn ``coils`` say; the same object at rest."""
    if not coils.turn_deg and not any(coils.shift_mm):
        return loop
    c, s = math.cos(math.radians(coils.turn_deg)), math.sin(math.radians(coils.turn_deg))

    def turned(v: tuple[float, float, float]) -> tuple[float, float, float]:
        return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])

    centre = tuple(a + b for a, b in zip(turned(loop.center_mm), coils.shift_mm, strict=True))
    return replace(loop, center_mm=centre, normal=turned(loop.normal))
