"""The seam a sampler sweep sets on the ONE built strategy, and the facts it is admitted on.

A sweep point is a strategy attribute, never a config copy or a rebuild (rule 26): the
validation sampler's step or guidance reader asks :func:`swept_steps` /
:func:`swept_guidance` first and falls back to its configured value when no point is set.
Each read is counted, so the runner can refuse a point that never reached a sampler.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SweepFacts",
    "SweepPoint",
    "sweep_facts_of",
    "sweep_point",
    "sweep_point_in_force",
    "swept_guidance",
    "swept_steps",
]

_ATTR = "_sampler_sweep_point"


@dataclass(frozen=True)
class SweepFacts:
    """What a strategy's validation sampler can take, as plain values.

    ``step_consumer`` names the sampler that reads the step count (``None``: nothing
    does); ``deterministic`` holds when a point's draws are fixed (the same seed per
    batch at every point); ``max_nfe`` is the largest ``nfe`` the sampler takes as a plain
    step count, where known.
    """

    step_consumer: str | None = None
    deterministic: bool = False
    field_guided: bool = False
    guidance_trained: bool = False
    max_nfe: int | None = None


@dataclass
class SweepPoint:
    """One grid value in force; ``reads`` counts the sampler calls that consumed it."""

    axis: str
    value: float
    reads: int = 0


def sweep_facts_of(strategy: Any) -> SweepFacts:
    """The strategy's own facts, or the empty set for a strategy that publishes none."""
    facts = getattr(strategy, "sampler_sweep_facts", None)
    return facts() if callable(facts) else SweepFacts()


@contextlib.contextmanager
def sweep_point(strategy: Any, axis: str, value: float) -> Iterator[SweepPoint]:
    """Set one grid value on ``strategy`` for the duration of a pass, then clear it."""
    if getattr(strategy, _ATTR, None) is not None:
        raise RuntimeError("a sampler sweep point is already in force on this strategy")
    point = SweepPoint(axis, float(value))
    setattr(strategy, _ATTR, point)
    try:
        yield point
    finally:
        setattr(strategy, _ATTR, None)


def sweep_point_in_force(strategy: Any) -> bool:
    """Whether a sweep point is set, so a pass is a grid point and not the headline."""
    return getattr(strategy, _ATTR, None) is not None


def _read(strategy: Any, axis: str) -> float | None:
    point = getattr(strategy, _ATTR, None)
    if point is None or point.axis != axis:
        return None
    point.reads += 1
    return point.value


def swept_steps(strategy: Any) -> int | None:
    """The step count of the ``nfe`` point in force, else ``None``."""
    value = _read(strategy, "nfe")
    return None if value is None else int(value)


def swept_guidance(strategy: Any) -> float | None:
    """The guidance scale of the ``cfg`` point in force, else ``None``."""
    return _read(strategy, "cfg")
