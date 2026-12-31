"""What the ``solver_items`` route refuses, and its item of the plane spec, from config alone."""

from __future__ import annotations

from typing import Any

from spectramr.data.index.solver_items_index import ROUTE
from spectramr.data.plane_spec.as_measured import as_measured_defects
from spectramr.data.precision import PrecisionPlan, precision_options
from spectramr.data.staging.plane_sources import PLANE_SOURCES

__all__ = ["ROUTE", "require_items_served", "solver_items_defects", "solver_items_split"]


def solver_items_defects(data: Any) -> list[tuple[str, str]]:
    """``(yaml key, message)`` for everything ``data`` declares that this route would not apply."""
    out = as_measured_defects(data, ROUTE)
    if data.precision.mode != "single":
        key = "data.precision.mode"
        out.append((key, f"{ROUTE} serves single precision, which the solvers read: unset {key}."))
    if not data.solver_items.score:
        key = "data.solver_items.score"
        out.append((key, f"{ROUTE} scores the references named in {key}: name at least one."))
    return out


def require_items_served(data: Any) -> None:
    """Raise with every defect of ``data``."""
    if defects := solver_items_defects(data):
        raise ValueError(" | ".join(message for _, message in defects))


def solver_items_split(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    """The spec's item, the same for every role: the files are served as they are."""
    del validation
    require_items_served(data)
    source = PLANE_SOURCES[ROUTE]
    return source.kind, source.options([("kspace_roles", []), *precision_options(precision)])
