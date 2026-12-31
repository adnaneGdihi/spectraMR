"""What the library is asked of the patients of a run before any scan, by the audit and by the run."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from spectramr.data.plane.datasets._head_patients import require_head
from spectramr.data.plane.datasets._labelled_patients import require_labelled
from spectramr.data.plane.datasets._scanner_twin_connected_body import require_body
from spectramr.data.plane.datasets._scanner_twin_course_diseases import require_courses
from spectramr.data.plane.datasets._scanner_twin_diffusion import require_fibres
from spectramr.data.plane.datasets._scanner_twin_magnetic import require_magnetic
from spectramr.data.plane.datasets._scanner_twin_published import (
    require_perfused,
    require_published,
)
from spectramr.data.plane.datasets._scanner_twin_structure import require_structure

__all__ = ["CHECKS", "require_patients_of"]

#: Each raises a ``ValueError`` that names the setting.
CHECKS: tuple[Callable[[Any], None], ...] = (
    require_structure, require_body, require_magnetic, require_courses, require_published,
    require_perfused, require_fibres, require_labelled, require_head,
)  # fmt: skip


def require_patients_of(config: Any) -> None:
    """Raise for the first setting of ``config`` whose patients the library does not draw."""
    for check in CHECKS:
        check(config)
