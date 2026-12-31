"""The options of ``data.scanner_twin.saturation`` that choose and vary its pools and move the head between
its images, in the terms of ``spectramr_io``. SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.core.native_extension import extension_submodule

__all__ = ["choice_of", "poses_of", "spread_of"]

_SPREAD = ("pool_cv", "pool_spatial_cv", "pool_length_mm")


def choice_of(row: Any) -> dict[str, Any]:
    """``table`` and ``measured`` of ``tissue_pools``, those that are set."""
    asked = {
        name: value for name in ("table", "measured") if (value := getattr(row, name)) is not None
    }
    if asked:
        user = f"data.scanner_twin.saturation.{next(iter(asked))}"
        extension_submodule(user, "pool_values", ("TABLES", "asymmetry_check"))
    return asked


def spread_of(row: Any) -> dict[str, Any]:
    """The spread options of ``tissue_pools`` that are set; the patient's own seed draws from them."""
    asked = {name: value for name in _SPREAD if (value := getattr(row, name)) is not None}
    if asked:
        user = f"data.scanner_twin.saturation.{next(iter(asked))}"
        extension_submodule(user, "pool_spread", ("check_spread",))
    return asked


def poses_of(row: Any, seed: int) -> dict[str, Any]:
    """``poses`` ``(image, 3)`` of a saturation scan, drawn as those of a functional run: the first
    image is at rest. Empty without ``motion``."""
    if row.motion is None:
        return {}
    user = "data.scanner_twin.saturation.motion"
    extension_submodule(user, "saturation_check", ("check_poses",))
    library = extension_submodule(user, "functional_nuisance", ("HeadMotion", "draw_poses"))
    m = row.motion
    motion = library.HeadMotion(
        walk_mm=m.walk_mm, walk_deg=m.walk_deg, jerk_rate=m.jerk_rate, jerk_mm=m.jerk_mm,
        jerk_deg=m.jerk_deg, step_mm=m.step_mm, step_deg=m.step_deg,
    )  # fmt: skip
    return {"poses": library.draw_poses(motion, row.scan.images, seed)}
