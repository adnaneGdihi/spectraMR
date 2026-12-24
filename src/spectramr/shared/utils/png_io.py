"""Grid pixels for the PNG diagnostics written during a run."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

__all__ = ["png_grid_pixels"]


def png_grid_pixels(tensor: torch.Tensor, **grid_kwargs: Any) -> np.ndarray:
    """The uint8 ``(H, W, C)`` pixels ``torchvision.utils.save_image`` would write.

    The file itself is written by ``WriterService`` (``data/plane/writers/encoders.py``).
    """
    from torchvision.utils import make_grid

    grid = make_grid(tensor, **grid_kwargs)
    return grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
