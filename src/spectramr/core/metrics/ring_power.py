r"""Radial power of the acquired per-coil k-space in three rings, against the target.

The scalar errors the cohort reports (``hfen``, ``unacquired_bin_nrmse``) do not say which
radii carry the deficit. A reconstruction can recover the centre and blur every ring beyond
it, and a whole-band average hides that. These metrics split the acquired bins into rings of
radius :math:`\rho = |k| / (\min(H,W)/2)`:

.. math::

    \text{mid1} \in [\tfrac18, \tfrac14), \quad
    \text{mid2} \in [\tfrac14, \tfrac12), \quad
    \text{high} \in [\tfrac12, \tfrac34)

and report, per ring, the power ratio :math:`P_{\hat{x}}/P_x`, the NRMSE and the target SNR
against :func:`noise_floor`. ``ring_power_ratio`` is read "higher is better" because the cohort
lives below 1 (a deficit); a ratio above 1 is the hallucination side and is policed by the
selection guard, not by the direction.

Bins are the per-coil complex k-space the validation seam hands over, not images: a SENSE or
RSS image re-transformed to k-space mixes acquired and unacquired bins. The acquired bins are
``acquirable_bins`` of the target (the same rule ``unacquired_bin_nrmse`` uses), so the
never-acquired phase-encode lines are excluded from every ring. ``ring_<kind>_<ring>`` scores
every acquired bin in the ring, measured or not.

``ring_power_ratio_<ring>_measured`` and ``ring_power_ratio_<ring>_unmeasured`` restrict the same
ratio to the acquirable bins the rung mask measured and to those it left out; their numerators and
denominators add up to the unsplit ring's. A data-consistency step that drops measured content
lowers the first; a network that does not fill the gap lowers the second. A split with no bin or
no target energy in a ring (no unmeasured bin at an identity rung) is NaN, as the unsplit ratio is.
"""

from __future__ import annotations

import math
from functools import cache, lru_cache

import torch
from torch import Tensor

from spectramr.core.metrics.acquired_bin_error import (
    _measured,
    acquirable_bins,
    shared_acquirable_bins,
)
from spectramr.core.metrics.batch_memo import memo
from spectramr.core.metrics.nr_consistency import _as_complex_image

NAN = float("nan")

#: Ring edges as fractions of the Nyquist radius ``min(H, W) / 2``.
EDGES: tuple[float, ...] = (1 / 8, 1 / 4, 1 / 2, 3 / 4)
RING_PARTITION: tuple[str, ...] = ("centre", "mid1", "mid2", "high", "outer")  # RINGS: 1-3
#: ``(ring name, index)``; the index selects a column of :class:`RingStats`.
RINGS: tuple[tuple[str, int], ...] = (("mid1", 0), ("mid2", 1), ("high", 2))
#: The noise floor is read from bins at or beyond this fraction of the Nyquist radius.
NOISE_FROM = 0.85
#: Columns of the per-ring feature stack: error power, target power, prediction power, bin count.
_FEATURES = 4
#: Scatter slot for bins outside every ring; sliced away before use.
_DUMP = len(RINGS)
#: ``(suffix, row of the "split" statistics)`` of the measured/unmeasured power ratios.
SPLITS: tuple[tuple[str, int], ...] = (("measured", 0), ("unmeasured", 1))


@cache
def _edges(device: torch.device) -> Tensor:
    """Ring edges on ``device``, built once: a per-call ``torch.tensor`` is a host-to-device copy."""
    return torch.tensor(EDGES, device=device)


def ring_partition(height: int, width: int, device: torch.device) -> Tensor:
    return torch.bucketize(_radius(height, width, device), _edges(device), right=True)


@lru_cache(maxsize=8)
@torch.inference_mode(False)  # an inference tensor cached here could not enter autograd later
def _radius(height: int, width: int, device: torch.device) -> Tensor:
    """``[H*W]`` radius in units of the Nyquist radius, DC at ``(H//2, W//2)``; read-only."""
    ky = torch.arange(height, device=device, dtype=torch.float32) - height // 2
    kx = torch.arange(width, device=device, dtype=torch.float32) - width // 2
    nyquist = min(height, width) / 2
    return torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).flatten() / nyquist


def noise_floor(target: Tensor, acquired: Tensor | None = None) -> Tensor:
    """Per-sample per-coil noise power sigma^2 estimated from the target's outer acquired k-space.

    The median of an exponential power spectrum is ``ln 2`` times its mean, so the median of the
    acquired bins at ``rho >= 0.85`` divided by ``ln 2`` estimates sigma^2 for complex Gaussian
    noise. Returns ``[B]``; a sample with no such bin is NaN, not a guess. ``acquired`` is
    ``acquirable_bins(target)`` when the caller already has it.
    """
    k = _as_complex_image(target)
    batch, _, height, width = k.shape
    outer = (_radius(height, width, k.device) >= NOISE_FROM).view(1, 1, -1)
    acquired = acquirable_bins(k) if acquired is None else acquired
    keep = acquired.view(batch, 1, -1) & outer
    values = (k.abs().pow(2).reshape(batch, k.shape[1], -1)).masked_fill(~keep, NAN)
    return torch.nanmedian(values.reshape(batch, -1), dim=1).values / math.log(2.0)


def ring_statistics(
    prediction: Tensor, target: Tensor, *, with_noise: bool = True, mask: Tensor | None = None
) -> dict[str, Tensor]:
    """Batch-summed error, target and prediction power, bin count per ring, and sigma^2.

    Each entry is a ``[len(RINGS)]`` tensor except ``sigma2``, a scalar (the batch mean of
    :func:`noise_floor`, NaN unless ``with_noise``: the median sort is only needed for SNR).
    With ``mask`` (the rung's sampling support), ``split`` is ``[2, 4, len(RINGS)]``: the same
    four features over the acquirable bins the mask measured (row 0) and left out (row 1).
    """
    pred = _as_complex_image(prediction)
    tgt = _as_complex_image(target)
    batch, _, height, width = tgt.shape
    bins = shared_acquirable_bins(tgt)
    acquired = bins.view(batch, -1).to(torch.float32)
    sets = acquired[:, None, :]
    if mask is not None:
        measured = _measured(mask, tgt).reshape(batch, -1).to(torch.float32)
        sets = torch.stack([acquired, acquired * measured, acquired * (1.0 - measured)], dim=1)
    slot = (ring_partition(height, width, tgt.device) - 1) % (_DUMP + 1)  # centre, outer: dump
    p_pow = tgt.abs().pow(2).sum(dim=1).reshape(batch, -1)
    q_pow = pred.abs().pow(2).sum(dim=1).reshape(batch, -1)
    e_pow = (pred - tgt).abs().pow(2).sum(dim=1).reshape(batch, -1)
    features = torch.stack([e_pow, p_pow, q_pow, torch.ones_like(p_pow)], dim=1)
    features = (sets[:, :, None, :] * features[:, None, :, :]).flatten(1, 2)
    # One GEMM against the ring membership matrix: batch, bin set and feature fold into rows.
    membership = torch.nn.functional.one_hot(slot, _DUMP + 1).to(features.dtype)
    sums = torch.matmul(features, membership)[:, :, : len(RINGS)]
    summed = sums.sum(dim=0).view(sets.shape[1], _FEATURES, len(RINGS))
    if with_noise:
        sigma2 = memo("noise_floor", lambda: noise_floor(tgt, bins), tgt).nanmean()
    else:
        sigma2 = torch.full((), NAN, device=tgt.device)
    stats = {
        "error": summed[0, 0],
        "target": summed[0, 1],
        "prediction": summed[0, 2],
        "count": summed[0, 3],
        "coils": torch.full((), float(tgt.shape[1]), device=tgt.device),
        "sigma2": sigma2,
    }
    if mask is not None:
        stats["split"] = summed[1:]
    return stats


__all__ = ["EDGES", "RINGS", "SPLITS", "noise_floor", "ring_statistics"]
