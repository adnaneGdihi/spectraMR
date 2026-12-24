"""One crop window shared by every output of a twin call (the post-twin patch)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["CropWindow", "draw_window"]


@dataclass(frozen=True)
class CropWindow:
    """An in-plane window ``size`` at ``(top, left)`` of an ``input_size`` grid."""

    top: int
    left: int
    size: tuple[int, int]
    input_size: tuple[int, int]

    def apply(self, value: torch.Tensor) -> torch.Tensor:
        """``value`` cut to the window; a tensor not on the input grid raises."""
        if tuple(value.shape[-2:]) != self.input_size:
            raise ValueError(
                f"a post-twin crop is cut from the {self.input_size} grid of the twin call; "
                f"got a tensor of in-plane size {tuple(value.shape[-2:])}"
            )
        h, w = self.size
        return value[..., self.top : self.top + h, self.left : self.left + w]


def draw_window(input_size: tuple[int, int], crop: tuple[int, int]) -> CropWindow | None:
    """A uniformly placed ``crop`` window of ``input_size``; ``None`` when it is the whole grid.

    Drawn from the global RNG on the host, so a seeded run draws the same windows.
    """
    h, w = min(int(crop[0]), input_size[0]), min(int(crop[1]), input_size[1])
    if (h, w) == tuple(input_size):
        return None
    top = int(torch.randint(0, input_size[0] - h + 1, ()).item())
    left = int(torch.randint(0, input_size[1] - w + 1, ()).item())
    return CropWindow(top, left, (h, w), (int(input_size[0]), int(input_size[1])))
