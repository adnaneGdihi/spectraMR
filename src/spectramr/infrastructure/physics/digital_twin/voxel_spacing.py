"""The in-plane voxel size that turns the twin's millimetre motion knobs into pixels."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SPACING_MM",
    "mean_in_plane_mm",
    "mm_to_pixels",
    "resolve_voxel_spacing",
    "uniform_row",
    "warn_default_spacing",
]

#: Owner-sanctioned fallback when no source gives a voxel size; logged when data is read at it.
DEFAULT_SPACING_MM = (1.0, 1.0)

_WARNED_ARMS: set[str | None] = set()  # one warning per arm, not one per training step


def uniform_row(rows: torch.Tensor, name: str) -> tuple[float, float]:
    """The one ``(row, col)`` of a ``(B, 2)`` batch; samples at different values raise."""
    first = rows[0]
    if not bool((rows == first).all()):
        raise ValueError(
            f"the batch mixes {name} values {sorted({tuple(r) for r in rows.tolist()})}; the "
            "twin runs one per call, so batch samples of one voxel size together"
        )
    return float(first[0]), float(first[1])


def resolve_voxel_spacing(
    source: str,
    declared: Sequence[float] | None,
    stamped: tuple[float, float] | None,
) -> tuple[tuple[float, float], str]:
    """``((row_mm, col_mm), fov_source)`` per the owner rule.

    ``fov_source`` is ``header``, ``declared`` or ``default_1mm``.

    Raises:
        ValueError: ``source`` is not ``header`` or ``declared``, or ``declared`` has no value.
    """
    if source == "declared":
        if declared is None:
            raise ValueError("voxel_spacing_source: declared needs voxel_spacing_mm")
        return (float(declared[0]), float(declared[1])), "declared"
    if source != "header":
        raise ValueError(f"voxel_spacing_source must be 'header' or 'declared', got {source!r}")
    if stamped is not None:
        return stamped, "header"
    return DEFAULT_SPACING_MM, "default_1mm"


def warn_default_spacing(fov_source: str, arm: str | None) -> None:
    """Log, once per arm, that data is being read at the 1 mm default."""
    if fov_source != "default_1mm" or arm in _WARNED_ARMS:
        return
    _WARNED_ARMS.add(arm)
    logger.warning(
        "[DigitalTwin] arm %r: voxel_spacing_source 'header' found no per-sample voxel_spacing_mm "
        "(the loader stamped none); using the default 1.0 mm/px, so motion in mm equals pixels. "
        "Declare physics.digital_twin.voxel_spacing_source: declared with voxel_spacing_mm to "
        "set it.",
        arm,
    )


def mean_in_plane_mm(spacing_mm: tuple[float, float]) -> float:
    """The one in-plane voxel size the motion models take."""
    return 0.5 * (float(spacing_mm[0]) + float(spacing_mm[1]))


def mm_to_pixels(mm: float, spacing_mm: tuple[float, float]) -> float:
    """``mm`` in pixels of the mean in-plane voxel size."""
    return mm / mean_in_plane_mm(spacing_mm)
