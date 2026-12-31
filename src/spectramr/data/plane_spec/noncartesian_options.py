"""The ``noncartesian_samples`` route's refusals and ``DatasetIndex`` options, from config alone.

The route hands every slice over as measured: its samples, geometry and coil maps have one scale and
one order, which a transform, a normalization or a coil compression of the samples alone would break.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.index.noncartesian_index import ROUTE
from spectramr.data.plane_spec.as_measured import as_measured_defects
from spectramr.data.precision import PrecisionPlan, precision_options
from spectramr.data.staging.plane_sources import PLANE_SOURCES

__all__ = [
    "ROUTE",
    "noncartesian_defects",
    "noncartesian_split",
    "require_served",
]


def noncartesian_defects(data: Any) -> list[tuple[str, str]]:
    """The defects of a ``noncartesian_samples`` block."""
    return as_measured_defects(data, ROUTE)


def require_served(data: Any) -> None:
    """Raise with every defect of ``data``."""
    if defects := noncartesian_defects(data):
        raise ValueError(" | ".join(message for _, message in defects))


def noncartesian_split(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    """The spec's item, the same for every role: the files hold samples as given, no grid."""
    del validation
    require_served(data)
    source = PLANE_SOURCES[ROUTE]
    return source.kind, source.options([("kspace_roles", []), *precision_options(precision)])
