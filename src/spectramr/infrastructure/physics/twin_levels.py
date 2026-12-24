"""The one owner of every registry-dependent rule on the digital twin's degradation knobs.

``physics.digital_twin`` names its degradation axes in four places --
``progressive_degradations``, ``degradation_ranges``, ``degradation_schedules`` and
``severity_axes`` -- and a name the forward pass never looks up is a knob that is
read and silently ignored (pitfall #15). Which names are legal depends on the
simulator's native axes and on ``DEGRADATION_REGISTRY``, so the rule cannot live in
the config schema without importing infrastructure. It lives here, and is reached
from two entry points: the ``DigitalTwinSimulator`` constructor (every direct
constructor -- tests, sweeps, chain replay, generator kwargs -- stays guarded) and
the ``twin_degradation_knobs_known`` witness (so ``spectramr audit`` refuses a typo
at load time). The registry-free shape rules (range bounds, one owner per severity
axis) are owned by ``config.schemas.severity_axes`` and called from here too, so a
direct constructor cannot bypass them.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from spectramr.config.schemas.severity_axes import (
    reject_degradation_range_bounds,
    reject_severity_overlap,
)

__all__ = ["validate_degradation_knobs"]


def validate_degradation_knobs(
    *,
    progressive_degradations: Collection[str],
    degradation_ranges: Mapping[str, object],
    degradation_schedules: Mapping[str, object],
    severity_axes: Collection[str],
) -> None:
    """Raise ``ValueError`` on any degradation knob the twin would never read.

    ``severity_axes`` needs only its keys; a mapping of name to setting is accepted.
    """
    # Deferred: the registry's 2-D kernels import the simulator, which imports this module.
    from spectramr.config.schemas.severity_axes import NATIVE_DEGRADATION_AXES
    from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
    from spectramr.infrastructure.physics.digital_twin.levels import known_degradation_axes

    known = known_degradation_axes()
    bad_prog = [d for d in progressive_degradations if d not in known]
    if bad_prog:
        raise ValueError(
            f"Unknown progressive_degradations entries {bad_prog}. Valid: {sorted(known)}"
        )
    bad_range = [k for k in degradation_ranges if k not in known]
    if bad_range:
        raise ValueError(f"Unknown degradation_ranges keys {bad_range}. Valid: {sorted(known)}")
    bad_sched = [k for k in degradation_schedules if k not in known]
    if bad_sched:
        raise ValueError(f"Unknown degradation_schedules keys {bad_sched}. Valid: {sorted(known)}")
    reject_degradation_range_bounds(degradation_ranges)
    reject_severity_overlap(
        dict.fromkeys(severity_axes),
        degradation_ranges=degradation_ranges,
        degradation_schedules=degradation_schedules,
    )
    # A registry-only name runs as a standalone operator; a name in both banks runs natively.
    applied = [d for d in progressive_degradations if d not in NATIVE_DEGRADATION_AXES]
    for name in severity_axes:
        if name not in DEGRADATION_REGISTRY:
            raise ValueError(
                f"severity_axes[{name!r}] is not in DEGRADATION_REGISTRY; only registry "
                "axes have a declared physical range."
            )
        if name in NATIVE_DEGRADATION_AXES:
            raise ValueError(
                f"severity_axes[{name!r}] names a native twin axis, which the twin "
                "handles natively and never applies as a registry operator; use "
                "degradation_ranges for it."
            )
        if name not in applied:
            raise ValueError(
                f"severity_axes[{name!r}] is never applied: the twin runs a registry "
                f"axis only when progressive_degradations lists it (applied: "
                f"{applied}). Add it there or drop the setting."
            )
