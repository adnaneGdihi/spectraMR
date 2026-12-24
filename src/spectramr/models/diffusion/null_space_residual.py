r"""Stage A null-space residual: cells, SNR gate, free support and the coil-consistent draw.

One complex image-domain field is shaped by a scalar per cell in object k-space and pushed
through the coil maps (``SPEC_PHASE6_STAGE_A.md`` §1, §3):

.. math::

    r = \Pi_t\,\mathrm{acq}\,G\; F S\, \mathcal{F}^{-1}(s \odot \varepsilon),
    \qquad \varepsilon \sim \mathcal{CN}(0, I),\quad s = \sigma_s \sqrt{\kappa_{\text{cell}}}.

A cell is a ring of :data:`~spectramr.core.metrics.ring_power.RING_PARTITION` times a bucket of
the phase-encode distance to the nearest measured line. ``centre`` and ``outer`` are closed by
rule, as are the measured lines; a closed bin has cell ``-1``. :func:`free_bins` is the one owner
of the support a residual may occupy, and :func:`ring_snr_gate` the one owner of the gate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import torch
from torch import Tensor

from spectramr.core.metrics.ring_power import RING_PARTITION, ring_partition
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

#: Rings a residual may enter; ``centre`` and ``outer`` are closed by rule.
OPEN_RINGS: tuple[int, ...] = tuple(RING_PARTITION.index(n) for n in ("mid1", "mid2", "high"))
N_RINGS = len(RING_PARTITION)

__all__ = [
    "N_RINGS",
    "OPEN_RINGS",
    "cell_label",
    "check_residual_support",
    "draw_null_space_residual",
    "free_bins",
    "open_cells",
    "ring_gap_cells",
    "ring_snr_gate",
    "validate_gap_edges",
]


def validate_gap_edges(gap_edges: Sequence[int]) -> tuple[int, ...]:
    """``gap_edges`` as a tuple of strictly increasing ints >= 1; anything else raises."""
    edges = tuple(gap_edges)
    if not edges or any(isinstance(e, bool) or not isinstance(e, int) or e < 1 for e in edges):
        raise ValueError(f"gap_edges must be a non-empty sequence of ints >= 1, got {gap_edges!r}.")
    if any(b <= a for a, b in pairwise(edges)):
        raise ValueError(f"gap_edges must be strictly increasing, got {gap_edges!r}.")
    return edges


def cell_label(cell: int, gap_edges: Sequence[int]) -> str:
    """``"<ring>/gap<bucket>"`` of a cell id, the name calibration keys are built from."""
    n_buckets = len(validate_gap_edges(gap_edges))
    if not 0 <= cell < N_RINGS * n_buckets:
        raise ValueError(f"cell {cell} is outside [0, {N_RINGS * n_buckets}).")
    return f"{RING_PARTITION[cell // n_buckets]}/gap{cell % n_buckets}"


def open_cells(gap_edges: Sequence[int]) -> tuple[int, ...]:
    """Every cell id a residual can occupy: the open rings times every gap bucket."""
    n_buckets = len(validate_gap_edges(gap_edges))
    return tuple(r * n_buckets + b for r in OPEN_RINGS for b in range(n_buckets))


def _measured(mask: Tensor) -> Tensor:
    """``[B, H, W]`` bool of the bins any channel of a ``[B, 1|C, H, W]`` mask measured."""
    if mask.dim() != 4:
        raise ValueError(f"mask must be [B, 1|C, H, W], got shape {tuple(mask.shape)}.")
    m = mask.real if torch.is_complex(mask) else mask
    return m.amax(dim=1) > 0


def ring_gap_cells(mask: Tensor, line_dim: int | None, gap_edges: Sequence[int]) -> Tensor:
    """``[B, H, W]`` long cell id ``ring * len(gap_edges) + bucket``; ``-1`` where closed.

    The gap of a line is its distance along ``line_dim`` to the nearest measured line; the
    bucket is the index of ``gap`` in ``gap_edges[1:]``. A bin is closed when it is measured,
    when its gap is below ``gap_edges[0]`` or when its ring is not in :data:`OPEN_RINGS`.
    """
    edges = validate_gap_edges(gap_edges)
    if line_dim not in (-1, -2):
        raise ValueError(f"line_dim must be -1 or -2 (a Cartesian line mask), got {line_dim!r}.")
    measured = _measured(mask)
    batch, height, width = measured.shape
    lines = measured.any(dim=-2 if line_dim == -1 else -1)  # [B, L]
    n_lines = lines.shape[-1]
    idx = torch.arange(n_lines, device=mask.device)
    dist = (idx[:, None] - idx[None, :]).abs().expand(batch, n_lines, n_lines)
    gap = dist.masked_fill(~lines[:, None, :], n_lines).amin(dim=-1)  # [B, L]
    if len(edges) > 1:
        bucket = torch.bucketize(gap, torch.tensor(edges[1:], device=mask.device), right=True)
    else:
        bucket = torch.zeros_like(gap)
    if line_dim == -1:
        gap, bucket = gap[:, None, :], bucket[:, None, :]
    else:
        gap, bucket = gap[:, :, None], bucket[:, :, None]
    ring = ring_partition(height, width, mask.device).view(1, height, width)
    cell = ring * len(edges) + bucket
    is_open = torch.isin(ring, torch.tensor(OPEN_RINGS, device=mask.device))
    closed = measured | (gap < edges[0]) | ~is_open
    return torch.where(closed, torch.full_like(cell, -1), cell)


def ring_snr_gate(
    measurement: Tensor, obs: Tensor, noise_sigma: Tensor | None, tau: float
) -> Tensor:
    """``[B, len(RING_PARTITION)]`` bool: ring ``j`` is open where ``SNR_j >= tau``.

    ``SNR_j = sum |y|^2 / (sigma_s^2 n) - 1`` over the ``n`` measured coil-bins of ring ``j``
    (``obs`` broadcast across coils); a ring with no measured bin is closed. ``noise_sigma`` is
    the ``[B]`` complex noise std per coil-bin in the measurement's units.
    """
    if noise_sigma is None:
        raise ValueError(
            "ring_snr_gate needs a measured noise sigma; noise_sigma_source='estimate' supplies none."
        )
    if (
        isinstance(tau, bool)
        or not isinstance(tau, (int, float))
        or not math.isfinite(tau)
        or tau <= 0
    ):
        raise ValueError(f"gate tau must be a finite float > 0, got {tau!r}.")
    if measurement.dim() != 4 or obs.dim() != 4:
        raise ValueError("measurement and obs must be [B, C, H, W] and [B, 1|C, H, W].")
    batch, _, height, width = measurement.shape
    real = measurement.real.dtype
    o = obs.real if torch.is_complex(obs) else obs
    weight = (o > 0).to(real).expand(measurement.shape)
    power = (measurement.abs().pow(2) * weight).sum(dim=1).reshape(batch, -1)
    count = weight.sum(dim=1).reshape(batch, -1)
    ring = ring_partition(height, width, measurement.device)
    onehot = torch.nn.functional.one_hot(ring, N_RINGS).to(real)
    p_ring, n_ring = power @ onehot, count @ onehot  # [B, N_RINGS]
    sigma = torch.as_tensor(noise_sigma, device=measurement.device).to(real).reshape(-1)
    if not bool(torch.isfinite(sigma).all() & (sigma > 0).all()):
        raise ValueError("noise_sigma must be finite and > 0 for every sample.")
    sigma2 = sigma.pow(2).expand(batch)[:, None]
    snr = p_ring / (sigma2 * n_ring.clamp_min(1.0)) - 1.0
    return (n_ring > 0) & (snr >= tau)


def free_bins(
    mask: Tensor, acquirable: Tensor, gate: Tensor, cells: Tensor, kappa: Tensor
) -> Tensor:
    """``[B, H, W]`` bool support of the residual: ``(1 - M_t) * acquirable * gate``.

    Zero outside :data:`OPEN_RINGS` and in closed cells (``cells < 0``), and wherever the
    per-bin ``kappa`` map (or any map that is zero exactly where kappa is) is not positive.
    """
    measured = _measured(mask)
    batch, height, width = measured.shape
    acq = acquirable.amax(dim=1) if acquirable.dim() == 4 else acquirable
    ring = ring_partition(height, width, mask.device).view(height, width)
    ring_open = gate.to(torch.bool)[:, ring]  # [B, H, W]
    free = ~measured & (acq.reshape(batch, height, width) > 0) & ring_open
    return free & (cells >= 0) & (kappa > 0)


def draw_null_space_residual(
    scale: Tensor, smaps: Tensor, free: Tensor, generator: torch.Generator
) -> Tensor:
    """``[B, C, H, W]`` residual ``free * F S ifft2c(scale * eps)``, one field for every coil.

    ``scale`` is the ``[B, H, W]`` object k-space std per bin, ``smaps`` the ``[B, C, H, W]``
    complex coil maps, ``free`` the support of :func:`free_bins`. ``eps`` is drawn on
    ``generator``'s device, so a seeded CPU generator reproduces the draw on any device.
    """
    if scale.dim() != 3 or smaps.dim() != 4 or scale.shape != smaps.shape[:1] + smaps.shape[2:]:
        raise ValueError(
            f"scale {tuple(scale.shape)} must be [B, H, W] and smaps {tuple(smaps.shape)} [B, C, H, W]."
        )
    shape = (scale.shape[0], 1, *scale.shape[1:])
    eps = torch.randn(shape, generator=generator, dtype=torch.complex64, device=generator.device)
    field = scale[:, None].to(torch.float32) * eps.to(scale.device)
    return fft2c(smaps * ifft2c(field)) * free[:, None].to(torch.float32)


def check_residual_support(residual: Tensor, free: Tensor) -> None:
    """Raise when ``residual`` carries energy on any bin outside ``free``."""
    off = residual.abs().amax(dim=1).masked_fill(free.to(torch.bool), 0.0)
    if bool((off > 0).any()):
        raise ValueError(
            f"residual is non-zero on {int((off > 0).sum())} bin(s) outside its free support "
            "(a measured bin, a never-acquired line, a gated ring or a closed cell)."
        )
