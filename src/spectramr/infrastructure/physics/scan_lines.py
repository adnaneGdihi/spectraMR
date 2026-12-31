"""Which stored sample each sample of a sequence is, and which lines were read while the patient lay still."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.differentiable_scan import Readouts

__all__ = ["match_lines", "shot_groups"]


def _places(k: torch.Tensor, extent_m: float, size: int, what: str) -> torch.Tensor:
    """Grid indices of the positions ``k`` (1/m), which must be different places of the stored grid."""
    at = k.double() * extent_m + size // 2
    found = at.round().long()
    if (at - found).abs().max() > 0.05 or found.min() < 0 or found.max() >= size:
        raise ValueError(f"the {what} of the sequence are not those of the {size} stored ones")
    if len(found.unique()) < len(found):
        raise ValueError(
            f"the sequence reads some {what} more than once, the file stores each once"
        )
    return found


def match_lines(
    mask: torch.Tensor, reads: Readouts, voxel_mm: tuple[float, float]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(lines, rows, columns)``: the lines of ``reads`` that ``mask`` ``[H, W]`` says were measured, the
    k-space row of each, and the column of each sample. ``voxel_mm`` is ``(y, x)``."""
    h, w = mask.shape
    held = mask > 0
    measured = held.any(1)
    if not measured.any() or not held[measured].all():
        raise ValueError("a line is measured in part; phase encoding must run over the rows")
    rows = _places(reads.ky, voxel_mm[0] * 1e-3 * h, h, "lines")
    columns = _places(reads.kx, voxel_mm[1] * 1e-3 * w, w, "samples of a line")
    lines = measured[rows].nonzero()[:, 0]
    if len(lines) < (count := int(measured.sum())):
        raise ValueError(f"the sequence reads {len(lines)} of the {count} measured lines")
    return lines, rows[lines], columns


def shot_groups(reads: Readouts, count: int) -> tuple[torch.Tensor, ...]:
    """The lines in ``count`` groups of about equal size in the order they were read; those of one
    excitation stay together, so there may be fewer groups."""
    if count < 1:
        raise ValueError(f"the groups of lines must be at least 1, got {count}")
    shot = torch.unique(reads.start, return_inverse=True)[1]
    group = shot * min(count, int(shot.max()) + 1) // (int(shot.max()) + 1)
    return tuple((group == g).nonzero()[:, 0] for g in range(int(group.max()) + 1))
