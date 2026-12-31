"""The masks of a flow item, whose lumen moves with the beat or does not.

``vessel_mask`` is ``[*lead, *grid]`` for vessels with fixed walls and ``[*lead, T, *grid]`` for moving ones;
``inlet_mask`` and ``outlet_mask`` have the velocity directions in ``lead``. Which of the two a run has is a fact of
its config (``scanner_twin_vessels.lumen_moves``), never read off the shape: a mask that does not fit is refused,
because broadcasting would score every phase with the lumen of another.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

__all__ = ["interior", "over_phases", "velocity_masks"]

#: Axes before the phases: the batch, and the velocity directions of a measurement plane.
_LEADS = {"vessel_mask": 1, "inlet_mask": 2, "outlet_mask": 2}


def over_phases(
    mask: torch.Tensor, *, moving: bool, frames: int, grid: Sequence[int], lead: int = 1, name: str = "vessel_mask"
) -> torch.Tensor:  # fmt: skip
    """``mask`` as ``[*lead, frames, *grid]``, or with one phase for all if the walls do not move.

    ``grid`` are the spatial axes of the velocity and ``lead`` the number of axes before the phases.
    """
    want = ((frames,) if moving else ()) + tuple(grid)
    if mask.ndim != lead + len(want) or tuple(mask.shape[lead:]) != want:
        walls = "moving walls, so a lumen for each phase" if moving else "fixed walls, so one lumen"
        raise ValueError(
            f"{name}: the config declares {walls}: {want} after {lead} axes, got {tuple(mask.shape)}"
        )
    return mask if moving else mask.unsqueeze(lead)


def interior(mask: torch.Tensor, axes: int = 3) -> torch.Tensor:
    """Bool: the voxels of ``mask`` whose neighbours along each of the last ``axes`` axes are in it too. A central
    difference there never reaches across a wall or the cut end of a vessel; the border of the grid cuts nothing."""
    own = mask > 0
    inside = own.clone()
    for d in range(-axes, 0):
        n = own.shape[d] - 1
        inside.narrow(d, 1, n).logical_and_(own.narrow(d, 0, n))
        inside.narrow(d, 0, n).logical_and_(own.narrow(d, 1, n))
    return inside


def velocity_masks(
    get: Callable[[str], Any], velocity: torch.Tensor, *, moving: bool
) -> dict[str, torch.Tensor]:
    """The masks that a batch holds (``get(name)``, None for one it lacks) for a ``velocity``
    ``[B, n_dir, T, *grid]``, each as :func:`over_phases` gives it."""
    frames, grid = velocity.shape[2], velocity.shape[3:]
    return {
        name: over_phases(mask, moving=moving, frames=frames, grid=grid, lead=lead, name=name)
        for name, lead in _LEADS.items()
        if (mask := get(name)) is not None
    }
