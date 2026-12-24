"""One owner for the declared held-out levels (``validation.gates.held_out_*``).

The severity grid is read by each severity operator as multipliers of its training strength
(motion_meta of ``training.motion``, virtual_fiducial of the twin's axes); diffusion reads its
own key, ``held_out_accelerations``, as rungs beyond the cascade.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.enums import HeldOutLevelKind, TwinSeverityAxis
from spectramr.core.cascade_levels import resolve_cascade_levels

GATE_GRID_KEY = "validation.gates.held_out_severity_grid"
ACCELERATIONS_KEY = "validation.gates.held_out_accelerations"
TWIN_LEVELS_KEY = "validation.gates.held_out_twin.levels"

#: Metric-key spelling of each kind's columns; recorded in provenance, read back by verify-run.
HELD_OUT_KEY_TEMPLATES = {
    HeldOutLevelKind.SEVERITY: "val_<m>_heldout_x<s>",
    HeldOutLevelKind.ACCELERATION: "val_<m>_heldout_<R>x",
    HeldOutLevelKind.VALIDATION_TWIN: "val_<m>_valtwin_x<s>",
}


def _declared_grid(config: Any) -> tuple[str, list[float]] | None:
    """``(key it was read from, points)`` for a gated grid, or None."""
    val = config.validation
    gates = getattr(val, "gates", None) if val is not None else None
    if not (gates.held_out_severity_eval if gates else False):
        return None
    grid = gates.held_out_severity_grid
    if not grid:
        return None
    return GATE_GRID_KEY, [float(s) for s in grid]


def held_out_severity_points(config: Any) -> list[float]:
    """Severities to evaluate beyond the training range; ``[]`` unless the gate is on."""
    found = _declared_grid(config)
    return [] if found is None else found[1]


def held_out_acceleration_points(config: Any) -> list[float]:
    """``validation.gates.held_out_accelerations`` when the gate is on, else ``[]``."""
    val = config.validation
    gates = getattr(val, "gates", None) if val is not None else None
    if not (gates.held_out_severity_eval if gates else False):
        return []
    return [float(r) for r in gates.held_out_accelerations or ()]


def declared_validation_twin(config: Any) -> Any | None:
    """``validation.gates.held_out_twin`` when the gate is on, else None."""
    val = getattr(config, "validation", None)
    gates = getattr(val, "gates", None) if val is not None else None
    if not (gates.held_out_severity_eval if gates else False):
        return None
    return getattr(gates, "held_out_twin", None)


def declared_held_out_levels(
    strategy_cls: type, config: Any
) -> dict[HeldOutLevelKind, tuple[str, tuple[float, ...]]]:
    """Kind -> ``(key, levels)`` the arm declares, one key per kind."""
    declared: dict[HeldOutLevelKind, tuple[str, tuple[float, ...]]] = {}
    found = _declared_grid(config)
    if found is not None:
        key, points = found
        declared[HeldOutLevelKind.SEVERITY] = (key, tuple(points))
    rungs = held_out_acceleration_points(config)
    if rungs:
        declared[HeldOutLevelKind.ACCELERATION] = (ACCELERATIONS_KEY, tuple(rungs))
    twin = declared_validation_twin(config)
    if twin is not None:
        declared[HeldOutLevelKind.VALIDATION_TWIN] = (TWIN_LEVELS_KEY, tuple(twin.levels))
    return declared


def held_out_blocker(strategy_cls: type, config: Any) -> str | None:
    """Why ``strategy_cls`` cannot deliver the held-out levels ``config`` declares, else None.

    The one predicate behind the strategy ``__init__`` refusal and the
    ``held_out_levels_have_a_reader`` witness.
    """
    declared = declared_held_out_levels(strategy_cls, config)
    if len(declared) > 1:
        keys = [key for key, _levels in declared.values()]
        return (
            f"{' and '.join(keys)} each declare held-out levels; one validation pass reads "
            "one held-out operator, so declare one of them, not both"
        )
    for kind, (key, levels) in declared.items():
        severity = kind is HeldOutLevelKind.SEVERITY
        why = _severity_grid_defect(levels) if severity else None
        if why is None and not severity and declared_severity_axes(config) is not None:
            why = (
                "validation.gates.held_out_severity_axes is read by severity operators "
                f"only, and {strategy_cls.__name__} reads the grid as {kind} levels"
            )
        if why is None and kind is HeldOutLevelKind.VALIDATION_TWIN:
            from spectramr.infrastructure.training.held_out_twin import validation_twin_blocker

            why = validation_twin_blocker(config)
        if why is None:
            why = strategy_cls.held_out_level_blocker(config, kind)
        if why is None and kind is HeldOutLevelKind.ACCELERATION:
            why = acceleration_rung_defect(config, levels)
        if why is not None:
            return f"{key}={list(levels)} declares held-out {kind} levels, but {why}"
    return None


def _severity_grid_defect(levels: tuple[float, ...]) -> str | None:
    """Why a severity grid cannot be scored as distinct held-out columns, else None."""
    inside = [s for s in levels if s <= 1.0]
    if inside:
        return (
            f"severity levels {inside} are not beyond the training severity (a held-out "
            "multiplier must exceed 1)"
        )
    names = [f"{s:g}" for s in levels]
    clashing = sorted({n for n in names if names.count(n) > 1})
    if clashing:
        return (
            f"levels {list(levels)} share the column suffix(es) {clashing} "
            "(val_<m>_heldout_x<s>), so one would overwrite another"
        )
    return None


def acceleration_rung_defect(config: Any, levels: tuple[float, ...]) -> str | None:
    """Why held-out accelerations are not rungs beyond training, within the schedule and off the cascade, else None.

    The training rate is ``undersampling.base_acceleration``, the rate the loader masks at.
    """
    under = config.undersampling
    if under is None:
        return "the arm declares no undersampling, so there is no training rate to exceed"
    rate = float(under.base_acceleration)
    inside = [r for r in levels if r <= rate]
    if inside:
        return (
            f"accelerations {inside} do not exceed the training rate "
            f"undersampling.base_acceleration={rate:g}"
        )
    ceiling = float(under.max_acceleration)
    beyond = [r for r in levels if r > ceiling]
    if beyond:
        return (
            f"accelerations {beyond} exceed undersampling.max_acceleration={ceiling:g}, the top "
            "of the schedule, so no timestep realises them"
        )
    cascade = {float(r) for r in resolve_cascade_levels(config.validation)}
    shared = [r for r in levels if r in cascade]
    if shared:
        return (
            f"accelerations {shared} are validation.cascade.levels rungs already scored in "
            "distribution, so the held-out column would duplicate them"
        )
    return None


#: Written on every validation step of a reading strategy, so "no grid" and "gate off" are
#: told apart from "no held-out rows" in the log.
HELD_OUT_COUNT_KEY = "val_heldout_severities"


def declared_severity_axes(config: Any) -> tuple[TwinSeverityAxis, ...] | None:
    """``validation.gates.held_out_severity_axes``, or None when undeclared (the legacy default)."""
    val = config.validation
    gates = getattr(val, "gates", None) if val is not None else None
    axes = getattr(gates, "held_out_severity_axes", None) if gates is not None else None
    return None if not axes else tuple(TwinSeverityAxis(a) for a in axes)


def held_out_metric_key(scale: float, name: str) -> str:
    """``val_hfen_heldout_x2`` for ``(2.0, "val_hfen")``; the ``val_`` prefix is not doubled.

    A ``/``-qualified key (a per-site column) keeps its qualifier last.
    """
    metric, sep, qualifier = name.partition("/")
    return f"val_{metric.removeprefix('val_')}_heldout_x{scale:g}{sep}{qualifier}"


def held_out_acceleration_key(accel: float, name: str) -> str:
    """``val_psnr_heldout_6.0x`` for ``(6.0, "val_psnr")``, built from the plan's template."""
    template = HELD_OUT_KEY_TEMPLATES[HeldOutLevelKind.ACCELERATION]
    return template.replace("<m>", name.removeprefix("val_")).replace("<R>", f"{accel}")


#: Written beside the metrics of a validation-twin pass (the count of its levels).
VALTWIN_COUNT_KEY = "val_valtwin_levels"


def valtwin_metric_key(level: float, name: str) -> str:
    """``val_hfen_valtwin_x1.5`` for ``(1.5, "val_hfen")``; a ``/`` qualifier stays last."""
    metric, sep, qualifier = name.partition("/")
    return f"val_{metric.removeprefix('val_')}_valtwin_x{level:g}{sep}{qualifier}"
