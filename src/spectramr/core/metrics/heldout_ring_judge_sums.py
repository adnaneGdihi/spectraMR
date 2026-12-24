"""Held-out judge sums per (split, feature, ring), split from :mod:`spectramr.core.metrics.heldout_ring_judge`."""

from __future__ import annotations

import torch
from torch import Tensor

from spectramr.core.metrics.acquired_bin_error import _measured
from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.core.metrics.ring_power import RINGS, SPLITS, _edges, _radius

_DUMP = len(RINGS)


def judge_statistics(
    prediction: Tensor,
    heldout_a: Tensor,
    heldout_b: Tensor | None,
    mask: Tensor,
    present: Tensor | None = None,
    *,
    acquirable: Tensor,
) -> Tensor:
    """``[len(SPLITS), 4, len(RINGS)]`` sums of P(z), <z,y_a>, <y_a,y_b> and bin count.

    Summed over the samples ``present`` marks as carrying ``heldout_b`` (every sample when
    ``present`` is None, none without ``heldout_b``). Split 0 is the measured ``acquirable``
    bins (``[B, H, W]`` bool), 1 the rest.
    """
    z = _as_complex_image(prediction)
    a = _as_complex_image(heldout_a)
    batch, _, height, width = a.shape
    if tuple(acquirable.shape) != (batch, height, width):
        raise ValueError(
            f"acquirable {tuple(acquirable.shape)} is not the [B, H, W] plane of heldout_a "
            f"{(batch, height, width)}."
        )
    acquired = acquirable.to(device=a.device).reshape(batch, -1).to(torch.float32)
    measured = _measured(mask, a).reshape(batch, -1).to(torch.float32)
    sets = torch.stack([acquired * measured, acquired * (1.0 - measured)], dim=1)
    if heldout_b is None:
        cross_ab = torch.zeros_like(acquired)
        weight = torch.zeros(batch, device=a.device)
    else:
        cross_ab = (a.conj() * _as_complex_image(heldout_b)).real.sum(dim=1).reshape(batch, -1)
        weight = torch.ones(batch, device=a.device) if present is None else present
        weight = weight.to(device=a.device, dtype=torch.float32).reshape(batch)
    features = torch.stack(
        [
            (z.real.square() + z.imag.square()).sum(dim=1).reshape(batch, -1),
            (z.conj() * a).real.sum(dim=1).reshape(batch, -1),
            cross_ab,
            torch.ones_like(acquired),
        ],
        dim=1,
    )
    ring = torch.bucketize(_radius(height, width, a.device), _edges(a.device), right=True) - 1
    slot = torch.where((ring >= 0) & (ring < len(RINGS)), ring, torch.full_like(ring, _DUMP))
    membership = torch.nn.functional.one_hot(slot, _DUMP + 1).to(features.dtype)
    weighted = sets[:, :, None, :] * features[:, None, :, :]
    # One GEMM against the ring membership: split and feature fold into rows, per sample.
    per_sample = torch.matmul(weighted.flatten(1, 2), membership)[:, :, : len(RINGS)]
    pooled = (per_sample * weight[:, None, None]).sum(dim=0)
    return pooled.view(len(SPLITS), 4, len(RINGS))


__all__ = ["judge_statistics"]
