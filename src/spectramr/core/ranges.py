"""One value out of a number or a range of a configuration."""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["between", "bounds"]


def bounds(value: Any) -> tuple[float, float]:
    """``(low, high)`` of a number or a range."""
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value)


def between(value: Any, gen: torch.Generator) -> float:
    """A draw from the range ``value``; a plain number takes its draw too, so it moves no other."""
    low, high = bounds(value)
    return low + (high - low) * float(torch.rand(1, generator=gen, dtype=torch.float64))
