"""The acquired phase-encode support of a sample, published before its coils are combined.

Root-sum-of-squares coil combination is non-linear, so combined k-space carries energy on
lines the scanner never acquired, and no test on it can recover the acquisition. The
multicoil k-space still has them as exact zeros, the rule the cohort applies
(``core.acquired_lines.acquired_lines``), so the dataset measures the support there, per slice.

The field means the lines the scanner acquired for this sample; the dataset refuses to
publish it where the served input is a split derivative of the repetition.

It is published as an IMAGE (:data:`ACQUIRED_SUPPORT_KEY`, a ``tio.LabelMap`` of the
support plane, ``(1, H, W, S)`` uint8) because the support is per slice: the training
queue's patch sampler picks one slice (and may crop) per patch, and only an image is
sliced and cropped with it. On validation the field stays ``[B, 1, H, W, D]`` in the batch
metadata and :func:`read_acquired_support` folds it as the input is folded. Scalar and
list subject fields do reach the batch too, but uncropped, so a per-volume ``[S, N]``
attribute could not say which slice a patch holds.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.batch_types import read_batch_field

__all__ = [
    "ACQUIRED_SUPPORT_KEY",
    "acquired_pe_support",
    "read_acquired_support",
    "support_volume",
]

#: Batch key of the support plane: ``[B, 1, H, W, D]`` collated, ``[B*D, 1, H, W]`` folded.
ACQUIRED_SUPPORT_KEY = "acquired_pe_support"
_AXES = (-1, -2)
_MASK_DTYPES = (torch.uint8, torch.bool)


def _checked_axis(phase_encode_axis: int) -> int:
    if phase_encode_axis not in _AXES:
        raise ValueError(f"phase_encode_axis must be one of {_AXES}, got {phase_encode_axis!r}.")
    return phase_encode_axis


def acquired_pe_support(kspace: torch.Tensor, phase_encode_axis: int) -> torch.Tensor:
    """``[S, N]`` bool: each slice's phase-encode lines that carry energy, before coil combine.

    ``kspace`` is ``(S, C, H, W)`` or ``(C, H, W)`` (one slice). An all-zero slice yields
    an empty row, which the consumer refuses by name.
    """
    from spectramr.core.acquired_lines import acquired_lines

    axis = _checked_axis(phase_encode_axis)
    slices = kspace if kspace.dim() == 4 else kspace.reshape(1, -1, *kspace.shape[-2:])
    return acquired_lines(slices, axis)


def support_volume(
    support: torch.Tensor, shape: tuple[int, int], phase_encode_axis: int
) -> torch.Tensor:
    """``(1, H, W, S)`` uint8 plane of ``[S, N]`` lines, the TorchIO image layout."""
    h, w = shape
    axis = _checked_axis(phase_encode_axis)
    lines = support.to(torch.uint8)
    plane = lines[:, None, :].expand(-1, h, w) if axis == -1 else lines[:, :, None].expand(-1, h, w)
    return plane.permute(1, 2, 0).unsqueeze(0).contiguous()


def read_acquired_support(
    batch: Any, rows: int, num_lines: int, line_dim: int, *, check_values: bool = False
) -> torch.Tensor:
    """``[rows, N]`` bool support for the ``rows`` k-space rows of ``batch``, on the field's device.

    A 5-D field still carries depth; it is folded into the batch axis subject-major, as the
    input is (``permute(0, 4, 1, 2, 3)``).

    The field must be an integer or bool mask (an intensity transform that touched it would
    have made it float); ``check_values`` adds the host read that it holds only 0 and 1.

    Raises:
        ValueError: the batch does not carry the field, its rows or lines disagree with the
            k-space, or it is not a binary mask.
    """
    field = read_batch_field(batch, ACQUIRED_SUPPORT_KEY)
    if isinstance(field, dict):
        field = field.get("data")
    if field is None:
        raise ValueError(
            f"The batch carries no {ACQUIRED_SUPPORT_KEY!r}: the acquired phase-encode support "
            "is published by a dataset that combines coils with data.acquisition declared "
            "(M4Raw single-contrast route, coils.processing_mode: rss)."
        )
    plane = torch.as_tensor(field)
    if plane.dim() == 5:
        b, c, h, w, d = plane.shape
        plane = plane.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
    if plane.dim() != 4 or plane.shape[0] != rows:
        raise ValueError(
            f"{ACQUIRED_SUPPORT_KEY!r} of shape {tuple(field.shape)} does not describe the "
            f"{rows} k-space rows of this batch."
        )
    if plane.dtype not in _MASK_DTYPES:
        raise ValueError(
            f"{ACQUIRED_SUPPORT_KEY!r} is {plane.dtype}, not a 0/1 mask: a transform rescaled "
            "or re-typed it, so it no longer says which lines were acquired."
        )
    if check_values and bool((plane > 1).any()):
        raise ValueError(f"{ACQUIRED_SUPPORT_KEY!r} holds values other than 0 and 1.")
    lines = plane[:, 0].amax(dim=-2 if _checked_axis(line_dim) == -1 else -1) > 0
    if lines.shape[-1] != num_lines:
        raise ValueError(
            f"{ACQUIRED_SUPPORT_KEY!r} has {lines.shape[-1]} lines; the k-space has "
            f"{num_lines} along the phase-encode axis."
        )
    return lines
