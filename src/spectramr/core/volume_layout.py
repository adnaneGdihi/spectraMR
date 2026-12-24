"""The one volume layout the slice-wise losses and metrics read: ``[B, C, H, W, D]``, depth last.

Collation stacks TorchIO volumes depth-last, so a loss or metric that applies a 2-D kernel folds
the trailing axis into the batch. A depth-second reading of the same tensor would score
``(W, D)`` planes instead of the acquired slices.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

import torch

__all__ = [
    "SLICE_AXIS",
    "VolumeFeed",
    "fold_depth_into_batch",
    "from_depth_second",
    "mean_over_depth",
    "to_depth_second",
    "unfold_depth_from_batch",
    "volume_feed",
]

#: The axis a volume is sliced along: depth, the last axis of ``[B, C, H, W, D]``. A route whose
#: file stores slices elsewhere is canonicalised to depth-last by ``SliceVolumeDataset``.
SLICE_AXIS = -1


class VolumeFeed(StrEnum):
    """How a sample reaches the model, decided by :func:`volume_feed`."""

    WHOLE = "whole"  # as served: 2-D data, or a volume the 3-D patch covers
    SLICES = "slices"  # a volume cut along ``SLICE_AXIS``, one 2-D plane per row
    PATCHES = "patches"  # a volume larger than its 3-D patch


def volume_feed(
    data_rank: int, patch_size: Sequence[int] | str, volume_shape: Sequence[int] | None = None
) -> VolumeFeed:
    """Whether a sample of spatial rank ``data_rank`` is fed whole, as slices or as patches.

    The declared ``data.sampling.patch_size`` decides: a 2-entry patch, a depth of 1 or
    ``"auto"`` (a 2-D in-plane size) is 2-D, any other depth is 3-D. A volume (rank 3) with a 2-D
    patch is sliced along :data:`SLICE_AXIS`; with a 3-D patch it is patched, or whole when
    ``volume_shape`` ``(H, W, D)`` is given and the patch covers it. 2-D data is fed whole.

    Raises:
        ValueError: ``data_rank`` is not 2 or 3, or 2-D data meets a 3-D patch.
    """
    if data_rank not in (2, 3):
        raise ValueError(f"data rank {data_rank}: a sample is 2-D or a 3-D volume")
    patch = () if isinstance(patch_size, str) else tuple(int(p) for p in patch_size)
    patch_3d = len(patch) == 3 and patch[2] > 1
    if data_rank == 2:
        if patch_3d:
            raise ValueError(f"2-D data cannot be fed a 3-D patch_size={patch}")
        return VolumeFeed.WHOLE
    if not patch_3d:
        return VolumeFeed.SLICES
    if volume_shape is not None and all(
        p >= int(v) for p, v in zip(patch, volume_shape, strict=True)
    ):
        return VolumeFeed.WHOLE
    return VolumeFeed.PATCHES


def fold_depth_into_batch(*tensors: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], int]:
    """Fold the depth axis of 5-D tensors into the batch; other ranks pass through.

    Returns the tensors as ``[B * D, C, H, W]`` and ``D`` (``1`` when nothing was folded).
    A ``[B, C, 1, H, W]`` single slice is squeezed: depth-second is its only reading with
    a non-degenerate plane.
    """
    first = tensors[0]
    if first.ndim != 5:
        return tensors, 1
    if _is_depth_second_slice(first.shape):
        return tuple(t.squeeze(2) for t in tensors), 1
    b, c, h, w, d = first.shape
    return tuple(t.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w) for t in tensors), d


def mean_over_depth(per_slice: torch.Tensor, depth: int) -> torch.Tensor:
    """Average ``[B * D, ...]`` per-slice values back to ``[B, ...]``."""
    if depth == 1:
        return per_slice
    return per_slice.reshape(-1, depth, *per_slice.shape[1:]).mean(dim=1)


def _is_depth_second_slice(shape: Sequence[int]) -> bool:
    return shape[2] == 1 and shape[-1] > 1


def unfold_depth_from_batch(y: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Inverse of :func:`fold_depth_into_batch` for a 5-D input of ``shape``.

    ``[B * D, C', H, W]`` -> ``[B, C', H, W, D]``, or ``[B, C', 1, H, W]`` for the squeezed slice.
    """
    if _is_depth_second_slice(shape):
        return y.unsqueeze(2)
    return y.reshape(shape[0], -1, *y.shape[1:]).permute(0, 2, 3, 4, 1)


def to_depth_second(volume: torch.Tensor) -> torch.Tensor:
    """``[B, C, H, W, D]`` (loader, depth last) -> ``[B, C, D, H, W]`` for depth-second models."""
    if volume.ndim != 5:
        raise ValueError(
            f"to_depth_second expects a 5-D [B, C, H, W, D] volume, got {tuple(volume.shape)}"
        )
    return volume.permute(0, 1, 4, 2, 3)


def from_depth_second(volume: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`to_depth_second`: ``[B, C, D, H, W]`` -> ``[B, C, H, W, D]``."""
    if volume.ndim != 5:
        raise ValueError(
            f"from_depth_second expects a 5-D [B, C, D, H, W] volume, got {tuple(volume.shape)}"
        )
    return volume.permute(0, 1, 3, 4, 2)
