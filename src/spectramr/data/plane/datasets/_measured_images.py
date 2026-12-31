"""What is read off a measured slice on the host: its head and brain, and its resampling."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from scipy import ndimage

__all__ = ["head_and_brain", "resample"]


def head_and_brain(
    t1: torch.Tensor,
    t2: torch.Tensor,
    m0: torch.Tensor,
    margin: int = 3,
    one_piece: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The head from M0 and, inside it, the largest connected region with a soft-tissue T1,
    ``margin`` voxels of which part the brain from the scalp. ``one_piece`` keeps the largest part
    of the head alone, which leaves out noise that passed for signal beside it."""
    signal = (m0 > 0.25 * torch.quantile(m0, 0.97)) & (t1 > 0) & (t2 > 0)
    head = ndimage.binary_fill_holes(ndimage.binary_opening(signal.numpy())) & (m0 > 0).numpy()
    if one_piece and head.any():
        parts, count = ndimage.label(head)
        head = parts == 1 + int(ndimage.sum_labels(head, parts, range(1, count + 1)).argmax())
    soft = head & ((t1 > 550) & (t1 < 3900)).numpy()
    parts, count = ndimage.label(ndimage.binary_erosion(soft, iterations=margin))
    if not count:
        raise ValueError(
            "no brain was found in a measured slice: check scanner_twin.measured.slices"
        )
    sizes = ndimage.sum_labels(parts > 0, parts, range(1, count + 1))
    grown = ndimage.binary_dilation(parts == 1 + int(sizes.argmax()), iterations=margin)
    return torch.from_numpy(head), torch.from_numpy(ndimage.binary_fill_holes(grown) & head)


def resample(
    image: torch.Tensor, voxel: tuple[float, float], n: int, fov: float, mode: str
) -> torch.Tensor:
    """``image`` at the centres of an ``n x n`` grid over ``fov``, both centred; 0 outside it."""
    centres = (torch.arange(n, device=image.device) + 0.5) * fov / n - fov / 2
    y, x = (2 * centres / (size * v) for size, v in zip(image.shape, voxel, strict=True))
    grid = torch.stack(torch.meshgrid(y, x, indexing="ij")[::-1], dim=-1)[None]
    return F.grid_sample(image[None, None], grid, mode=mode, align_corners=False)[0, 0]
