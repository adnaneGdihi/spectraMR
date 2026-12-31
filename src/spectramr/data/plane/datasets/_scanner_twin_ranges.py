"""One value out of a range or a list of ``data.scanner_twin``, by a generator or a number in [0, 1)."""

from __future__ import annotations

import math
from typing import Any

from spectramr.core.ranges import between

__all__ = ["between", "choice", "span", "whole"]


def span(ends: Any, u: float) -> float:
    return float(ends[0] + (ends[1] - ends[0]) * u)


def whole(ends: tuple[float, float], u: float) -> int:
    """A whole number of the range ``ends``, both ends included."""
    low, high = math.ceil(ends[0]), math.floor(ends[1])
    return low + min(int(u * (high - low + 1)), high - low)


def choice(options: Any, u: float) -> Any:
    return options[min(int(u * len(options)), len(options) - 1)]
