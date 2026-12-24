"""The one rule for which k-space lines a scan acquired.

M4Raw stores 195 of 256 phase-encode lines (198 for FLAIR) and fastMRI brain a
per-volume share; a never-acquired line is exactly zero in every coil and slice. A
line is acquired when its magnitude sums above zero. The acceleration budget counts R
over these lines (``spectramr_io.masks.acquired_budget``) and the bin metrics drop
the others from both numerator and denominator (``core.metrics.acquired_bin_error``);
both read this module so the two cannot disagree. It sits in ``core`` because
``core.metrics`` may not import from ``models``.

Everything is tensor arithmetic on the input's device; only :func:`acquired_windows`, whose
result is a pair of slices per item, reads the host.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["acquirable_bins", "acquired_lines", "acquired_windows", "support_mismatch"]


def acquired_lines(kspace: Tensor, line_dim: int) -> Tensor:
    """``[B, N]`` bool: the lines along ``line_dim`` (-1 or -2) that carry energy, per sample.

    ``kspace`` is ``[B, ..., H, W]``; every axis between the batch and the plane
    (coils, slices) is summed over.
    """
    if line_dim not in (-1, -2):
        raise ValueError(f"line_dim must be -1 or -2, got {line_dim!r}.")
    plane = kspace.detach().abs()
    if line_dim == -2:
        plane = plane.transpose(-1, -2)
    return plane.flatten(1, -2).sum(1) > 0


def acquirable_bins(kspace: Tensor) -> Tensor:
    """``[B, H, W]`` bool: bins on no all-zero row and no all-zero column.

    Names no phase-encode axis: a bin is acquirable when both its row and its
    column were acquired, which holds whichever axis was encoded.
    """
    # One magnitude plane for both; no term is negative, so the summing order cannot change a bin.
    plane = kspace.detach().abs()
    plane = plane.flatten(1, -3).sum(1) if plane.ndim > 3 else plane
    rows, cols = plane.sum(-1) > 0, plane.sum(-2) > 0
    return rows[:, :, None] & cols[:, None, :]


def acquired_windows(bins: Tensor) -> list[tuple[slice, slice]]:
    """Per item of ``[B, H, W]``, the ``(rows, columns)`` box holding its acquired bins.

    From masked data a box ends at the last sampled line: an acquired line unsampled beyond
    it cannot be told from a never-acquired one. One host read for the whole batch.
    """
    ends = []
    for on in (bins.any(2), bins.any(1)):
        on = on.to(torch.uint8)
        ends += [on.argmax(1), on.shape[1] - on.flip(1).argmax(1)]
    return [(slice(t, b), slice(left, r)) for t, b, left, r in torch.stack(ends, 1).tolist()]


def support_mismatch(input_kspace: Tensor, target_kspace: Tensor, line_dim: int) -> Tensor:
    """``[B]`` bool: samples whose input and target acquired different lines.

    The two supports are equal only on the measurement BEFORE the rung mask (or a
    fully sampled input); after it, the input keeps a subset. A device tensor, so a
    caller can reduce it with ``any()`` at the one point it already syncs.
    """
    if input_kspace.shape[0] != target_kspace.shape[0]:
        raise ValueError(
            f"input batch {input_kspace.shape[0]} != target batch {target_kspace.shape[0]}."
        )
    if input_kspace.shape[-2:] != target_kspace.shape[-2:]:
        raise ValueError(
            f"input plane {tuple(input_kspace.shape[-2:])} != target plane "
            f"{tuple(target_kspace.shape[-2:])}."
        )
    a = acquired_lines(input_kspace, line_dim)
    b = acquired_lines(target_kspace, line_dim).to(a.device)
    return (a != b).any(dim=-1)
