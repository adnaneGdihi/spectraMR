"""One owner for scaling a training simulator's corruption axes by a severity level.

The laws live in :mod:`~spectramr.infrastructure.physics.severity_laws`.
:func:`scaled` applies them for the length of a ``with`` block and restores them in
``finally``; :func:`scalable_axes` and :func:`severity_bound_violation` answer the same
questions from the config, before a simulator exists.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from spectramr.config.schemas.enums import TwinSeverityAxis as Axis
from spectramr.infrastructure.physics.multi_acquisition import MultiAcquisitionSimulator
from spectramr.infrastructure.physics.severity_laws import (
    INERT_AXES,
    SEVERITY_LAWS,
    SeverityLaw,
    Value,
)

#: The axes ``DigitalTwinSimulator.at_severity(float)`` scales jointly (its pre-axis form).
LEGACY_SEVERITY_AXES: tuple[Axis, ...] = (Axis.MOTION, Axis.B0, Axis.B1)


def _method(sim_cls: type, owner: Any) -> str | None:
    return owner.method if issubclass(sim_cls, MultiAcquisitionSimulator) else None


def _inert_reason(sim_cls: type, method: str | None, axis: Axis) -> str:
    """``": <why>"`` when INERT_AXES says why ``method`` ignores ``axis``, else empty."""
    for (cls, inert_method, inert_axis), why in INERT_AXES.items():
        if issubclass(sim_cls, cls) and (inert_method, inert_axis) == (method, axis):
            return f": {why}"
    return ""


def laws_for(sim_cls: type, axis: Axis | str, method: str | None) -> tuple[SeverityLaw, ...]:
    """The laws ``sim_cls`` (with ``method``) reads for ``axis``; raises when there are none."""
    axis = Axis(axis)
    for cls in sim_cls.__mro__:
        laws = SEVERITY_LAWS.get((cls, axis))
        if laws is not None:
            break
    else:
        known = sorted(str(a) for c, a in SEVERITY_LAWS if issubclass(sim_cls, c))
        raise ValueError(f"{sim_cls.__name__} has no severity law for {axis!s}; known: {known}")
    live = tuple(law for law in laws if law.reads(method))
    if not live:
        raise ValueError(
            f"{sim_cls.__name__} method {method!r} reads nothing for {axis!s}"
            + _inert_reason(sim_cls, method, axis)
        )
    return live


def _level(axis: Axis, s: float) -> float:
    s = float(s)
    if not (math.isfinite(s) and s > 0.0):
        raise ValueError(f"severity level for {axis!s} must be finite and > 0, got {s}")
    return s


@contextmanager
def scaled(sim: Any, levels: Mapping[Axis | str, float]) -> Iterator[None]:
    """Hold ``sim`` at ``levels`` (axis -> multiplier) inside the block, then restore it.

    Every new value is computed and bounds-checked before any attribute is set.
    """
    if not levels:
        raise ValueError("scaled() needs at least one axis")
    sim_cls = type(sim)
    method = _method(sim_cls, sim)
    plan: dict[str, Value] = {}
    for key, raw in levels.items():
        axis = Axis(key)
        s = _level(axis, raw)
        for law in laws_for(sim_cls, axis, method):
            current = getattr(sim, law.attr)
            if current is None:
                raise ValueError(f"{sim_cls.__name__} method {method!r} reads nothing for {axis!s}")
            new = law.scale(current, s)
            why = law.refusal(new, sim)
            if why is not None:
                raise ValueError(f"{sim_cls.__name__} {axis!s} x{s:g}: {why}")
            plan[law.attr] = new
    previous = {attr: getattr(sim, attr) for attr in plan}
    for attr, value in plan.items():
        setattr(sim, attr, value)
    try:
        yield
    finally:
        for attr, value in previous.items():
            setattr(sim, attr, value)


def scalable_axes(sim_cls: type, cfg: Any) -> tuple[Axis, ...]:
    """Axes a simulator built from ``cfg`` reads, i.e. those a level would actually change."""
    method = _method(sim_cls, cfg)
    return tuple(
        axis
        for axis in Axis
        if any(
            law.reads(method) and law.configured(cfg) is not None
            for cls in sim_cls.__mro__
            for law in SEVERITY_LAWS.get((cls, axis), ())
        )
    )


def severity_bound_violation(
    sim_cls: type, cfg: Any, axes: Iterable[Axis | str], s_max: float
) -> str | None:
    """Why scaling ``axes`` of a ``cfg``-built simulator to ``s_max`` is refused, else None."""
    live = scalable_axes(sim_cls, cfg)
    method = _method(sim_cls, cfg)
    for key in axes:
        axis = Axis(key)
        if axis not in live:
            return f"{sim_cls.__name__} built from this config does not read {axis!s}" + (
                _inert_reason(sim_cls, method, axis)
            )
        s = _level(axis, s_max)
        for law in laws_for(sim_cls, axis, method):
            value = law.configured(cfg)
            if value is None:
                continue
            why = law.refusal(law.scale(value, s), None)
            if why is not None:
                return f"{sim_cls.__name__} {axis!s} x{s:g}: {why}"
    return None


def training_values(sim: Any) -> dict[str, dict[str, Value]]:
    """The value of every attribute a severity law scales, as ``sim`` holds it at training."""
    sim_cls = type(sim)
    method = _method(sim_cls, sim)
    record: dict[str, dict[str, Value]] = {}
    for axis in Axis:
        for cls in sim_cls.__mro__:
            for law in SEVERITY_LAWS.get((cls, axis), ()):
                value = getattr(sim, law.attr) if law.reads(method) else None
                if value is not None:
                    plain = list(value) if isinstance(value, tuple) else value
                    record.setdefault(str(axis), {})[law.attr] = plain
    return record
