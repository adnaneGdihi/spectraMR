"""The extension handle of the plane, through the one guarded import (``core.native_extension``).

The plane has no Python fallback: a missing extension, or one built before the plane's classes
existed, raises ImportError here, at import of ``spectramr.data.plane``.
"""

from __future__ import annotations

from types import ModuleType

from spectramr.core import native_extension

_REQUIRED = (
    "ImageCore",
    "SubjectCore",
    "TransformCore",
    "plane_stage_apply",
    "PlaneQueue",
    "plane_uniform",
    "plane_draw_seed",
    "plane_role_seed",
    "PlanePass",
    "plane_stack",
    "plane_weighted_cdf",
    "plane_aggregate_add",
    "reader_cache_invalidate",
)


native: ModuleType = native_extension.extension_for(
    "spectramr.data.plane has no Python fallback", _REQUIRED
)
