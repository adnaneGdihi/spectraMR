"""A synthetic head: a brain in a dark skull under a bright scalp, on a 3 mm grid."""

from __future__ import annotations

import numpy as np
import torch

SIZE, SPACING = (64, 72, 60), 3.0


def affine(shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A RAS affine whose centre is ``shift`` mm from the origin."""
    out = np.diag([SPACING] * 3 + [1.0])
    out[:3, 3] = -SPACING * (np.array(SIZE) - 1) / 2 + np.array(shift)
    return out


def head(at=(0.0, 0.0, 0.0), contrast=1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(image, brain)`` ``(1, X, Y, Z)`` of a head centred at ``at`` mm."""
    axes = [(torch.arange(n) - (n - 1) / 2) * SPACING - s for n, s in zip(SIZE, at, strict=True)]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    r = ((x / 66) ** 2 + (y / 82) ** 2 + (z / 62) ** 2).sqrt()
    brain = r < 1
    image = torch.zeros(SIZE)
    image[r < 1.22] = 0.9
    image[r < 1.12] = 0.05
    image[brain] = 0.6
    for centre, size, value in (((20, 30, 10), 14, 0.35), ((-25, -20, 15), 18, 0.8)):
        d = ((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2).sqrt()
        image[d < size] = value
    return (image**contrast)[None], brain[None]
