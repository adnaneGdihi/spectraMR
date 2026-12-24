"""Check a plan against what the Rust plane serves; the one decision is Rust's ``plane_spec_check``.

Rust parses the canonical bytes, checks the version and every section's keys, recomputes the
blake2b digest and looks up every dataset, stage, collate and writer kind, option and rule id in
its ``plane_table()``. A refusal raises :class:`PlaneRefused` naming area, kind and option.
"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Any

from spectramr.core import native_extension

if TYPE_CHECKING:
    from spectramr.data.plane_spec.spec import PlaneSpec


_REQUIRED = ("plane_spec_check", "plane_spec_digest", "plane_table", "plane_read_plan")


def _native() -> ModuleType:
    return native_extension.extension_for(
        "the plane spec check is Rust's (plane_spec_check)", _REQUIRED
    )


def plane_spec_digest(data: bytes) -> str:
    """The digest of ``data`` once Rust's parser accepts its form, version and section keys."""
    return _native().plane_spec_digest(bytes(data))


def validate_plane_spec(spec: PlaneSpec) -> str:
    """The plan's digest once Rust serves all of it; raise :class:`PlaneRefused` otherwise."""
    return _native().plane_spec_check(spec.to_bytes())


def read_plan(index: Any, *, shuffled: bool, budget_bytes: int, max_over_read_factor: float) -> dict:
    """Rust's read plan of a built ``DatasetIndex``; raise :class:`PlaneRefused` when a pass in
    that order would over-read past ``max_over_read_factor`` with a working set over the budget."""
    return _native().plane_read_plan(index, shuffled, budget_bytes, max_over_read_factor)


def plane_table() -> dict:
    """Rust's listing: ``{area: {kind: {"status", "options", "reason"}}}``."""
    return _native().plane_table()
