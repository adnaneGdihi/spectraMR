"""Per-batch sums the Stage A residual calibration is fitted from (``SPEC_PHASE6_STAGE_A.md`` §3).

The support comes from the A2 owners (:func:`ring_gap_cells`, :func:`ring_snr_gate`,
:func:`free_bins`); nothing here re-derives a cell, a gate or a free bin. The unit spread is the
exact expectation of :func:`draw_null_space_residual`'s power. Every tensor is in the raw scoring basis; the seam maps
the repetitions there and hands :func:`unit_spread_matrix` its basis map for the draws. Sums stay on device as 0-dim
tensors until :func:`finalize_sums`, so a pass syncs once.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, MutableMapping, Sequence

import torch
from torch import Tensor

from spectramr.core.metrics.ring_power import RING_PARTITION, ring_partition
from spectramr.infrastructure.calibration.residual_calibration import SUM_PARTS, UNIT_PART
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.diffusion.null_space_residual import (
    N_RINGS,
    cell_label,
    free_bins,
    open_cells,
    ring_gap_cells,
    ring_snr_gate,
    validate_gap_edges,
)
from spectramr.models.diffusion.residual_scales import kappa_key

__all__ = [
    "add_sums",
    "calibration_support",
    "cell_calibration_sums",
    "finalize_sums",
    "unit_spread_matrix",
]


def calibration_support(
    mask: Tensor,
    acquirable: Tensor,
    measurement: Tensor,
    noise_sigma: Tensor,
    *,
    line_dim: int,
    gap_edges: Sequence[int],
    gate_tau: float,
) -> tuple[Tensor, Tensor]:
    """``(cells, free)``: the cell map and the free bins at kappa = 1 on every open cell.

    A unit kappa map keeps the support independent of the kappa being fitted.
    """
    cells = ring_gap_cells(mask, line_dim, gap_edges)
    gate = ring_snr_gate(measurement, mask, noise_sigma, gate_tau)
    unit_kappa = (cells >= 0).to(torch.float32)
    return cells, free_bins(mask, acquirable, gate, cells, unit_kappa)


def unit_spread_matrix(
    smaps: Tensor,
    cells: Tensor,
    free: Tensor,
    noise_sigma: Tensor,
    *,
    gap_edges: Sequence[int],
    to_scoring_basis: Callable[[Tensor], Tensor],
) -> Tensor:
    """``[B, n_cells, n_open]`` expected energy landing in each cell from a unit draw per open cell.

    The A2 draw is ``free * F S F^-1 (s * eps)``, a convolution in k-space with the coil kernel
    ``h = F S F^-1 delta``, so its expected power is exact: ``free * (|L h|^2 conv s^2 1_cell)``
    summed over coils, with ``L = to_scoring_basis`` (a per-bin coil map) and ``s = sigma_s``.
    No Monte Carlo: the fit divides by these entries, and a sampled ``U`` carries its noise
    through ``cond(U)``.
    """
    edges = validate_gap_edges(gap_edges)
    batch, _, height, width = smaps.shape
    centre = torch.zeros(1, 1, height, width, dtype=smaps.dtype, device=smaps.device)
    centre[..., height // 2, width // 2] = 1
    kernel = to_scoring_basis(fft2c(smaps * ifft2c(centre)))
    kernel_power = kernel.abs().square().sum(dim=1, keepdim=True)  # [B, 1, H, W], centred
    opened = open_cells(edges)
    sigma2 = torch.as_tensor(noise_sigma, device=cells.device).reshape(-1).expand(batch) ** 2
    source = torch.stack([cells == c for c in opened], dim=1).to(torch.float32)  # [B, K, H, W]
    source = source * sigma2[:, None, None, None].to(torch.float32)
    # Centred circular convolution: ifft2c(fft2c(a) fft2c(b)) sqrt(HW).
    spectrum = fft2c(kernel_power.to(torch.complex64)) * fft2c(source.to(torch.complex64))
    power = ifft2c(spectrum).real.clamp_min(0) * math.sqrt(height * width)
    power = power.to(torch.float64) * free.reshape(batch, 1, height, width).to(torch.float64)
    index = cells.reshape(batch, 1, -1).clamp_min(0).expand(-1, len(opened), -1)
    landing = power.new_zeros(batch, len(opened), N_RINGS * len(edges))
    landing.scatter_add_(2, index, power.flatten(2))
    return landing.transpose(1, 2)


def _inner(x: Tensor, y: Tensor) -> Tensor:
    """``[B, H*W]`` coil-summed ``Re <x, y>`` in float64."""
    return (x.conj() * y).real.sum(dim=1).flatten(1).to(torch.float64)


def cell_calibration_sums(
    mu: Tensor,
    heldout_a: Tensor,
    heldout_b: Tensor,
    unit_spread: Tensor,
    mask: Tensor,
    free: Tensor,
    cells: Tensor,
    noise_sigma: Tensor,
    *,
    contrast: Sequence[str],
    group: Sequence[str],
    accel: float,
    gap_edges: Sequence[int],
    present: Tensor | None = None,
) -> dict[str, Tensor]:
    """0-dim sums keyed ``<kappa_key>|<part>`` per open cell and ``sigma|<ring key>|<part>``.

    ``mu`` and the repetitions are complex ``[B, C, H, W]`` in the scoring basis; ``unit_spread``
    comes from :func:`unit_spread_matrix`, ``free`` and ``cells`` from :func:`calibration_support`;
    ``present`` ([B]) drops slices without ``y_b``. ``group`` names each row's jackknife group
    (its subject id), so rows of one subject in different batches land in one group: the
    result is ``{group: {sum key: 0-dim tensor}}``.
    """
    edges = validate_gap_edges(gap_edges)
    batch = mu.shape[0]
    if len(contrast) != batch or not all(isinstance(c, str) for c in contrast):
        raise ValueError(f"contrast must be {batch} names, got {contrast!r}.")
    if len(group) != batch or not all(isinstance(g, str) and g for g in group):
        raise ValueError(f"group must be {batch} non-empty ids, got {group!r}.")
    for name, t in (("heldout_a", heldout_a), ("heldout_b", heldout_b)):
        if t.shape != mu.shape:
            raise ValueError(f"{name} {tuple(t.shape)} != mu {tuple(mu.shape)}.")
    weight = torch.ones(batch, dtype=torch.float64, device=mu.device)
    if present is not None:
        weight = present.to(device=mu.device, dtype=torch.float64).reshape(batch)
    on = free.reshape(batch, -1).to(torch.float64) * weight[:, None]
    a_mu, b_mu = heldout_a - mu, heldout_b - mu
    per_bin = (
        torch.stack(
            [
                _inner(a_mu, b_mu),  # cross = <a,b> - <mu,a> - <mu,b> + P(mu)
                torch.ones_like(on),
                _inner(mu, heldout_a),
                _inner(mu, mu),
            ],
            dim=1,
        )
        * on[:, None]
    )
    n_cells = N_RINGS * len(edges)
    opened = open_cells(edges)
    if tuple(unit_spread.shape) != (batch, n_cells, len(opened)):
        raise ValueError(
            f"unit_spread {tuple(unit_spread.shape)} != {(batch, n_cells, len(opened))}."
        )
    unit = unit_spread.to(torch.float64) * weight[:, None, None]
    index = cells.reshape(batch, 1, -1).clamp_min(0).expand_as(per_bin)
    per_cell = per_bin.new_zeros(batch, len(SUM_PARTS), n_cells).scatter_add_(2, index, per_bin)
    per_cell[:, SUM_PARTS.index("slices")] = (per_cell[:, SUM_PARTS.index("slices")] > 0).to(
        per_cell.dtype
    )

    height, width = mu.shape[-2:]
    measured = (mask.real if torch.is_complex(mask) else mask).amax(dim=1).flatten(1) > 0
    ring = torch.nn.functional.one_hot(ring_partition(height, width, mu.device), N_RINGS)
    ring = ring.to(torch.float64)
    meas = measured.to(torch.float64) * weight[:, None]
    sigma2 = torch.as_tensor(noise_sigma, device=mu.device).reshape(-1).expand(batch).double() ** 2
    diff2 = _inner(heldout_a - heldout_b, heldout_a - heldout_b) * meas @ ring  # [B, R]
    noise = (meas * mu.shape[1] * sigma2[:, None]) @ ring

    out: dict[str, dict[str, Tensor]] = {}
    for gid, name in sorted(set(zip(group, contrast, strict=True))):
        rows = torch.tensor(
            [g == gid and c == name for g, c in zip(group, contrast, strict=True)],
            device=mu.device,
        )
        sums = out.setdefault(gid, {})
        cell_sum = per_cell[rows].sum(dim=0)  # [parts, cells]
        unit_sum = unit[rows].sum(dim=0)  # [cells, open]
        for cell in opened:
            stem = kappa_key(cell_label(cell, edges), name, accel)
            for p, part in enumerate(SUM_PARTS):
                sums[f"{stem}|{part}"] = cell_sum[p, cell]
            for i, source in enumerate(opened):
                sums[f"{stem}|{UNIT_PART}{cell_label(source, edges)}"] = unit_sum[cell, i]
        d, n = diff2[rows].sum(dim=0), noise[rows].sum(dim=0)
        for r, ring_name in enumerate(RING_PARTITION):
            stem = kappa_key(ring_name, name, accel)
            sums[f"sigma|{stem}|diff2"], sums[f"sigma|{stem}|noise"] = d[r], n[r]
    return out


def add_sums(
    total: MutableMapping[str, dict[str, Tensor]], batch: Mapping[str, Mapping[str, Tensor]]
) -> None:
    """Accumulate one batch's per-group sums into ``total`` in place (on device)."""
    for gid, sums in batch.items():
        acc = total.setdefault(gid, {})
        for name, value in sums.items():
            acc[name] = acc[name] + value if name in acc else value.clone()


def finalize_sums(total: Mapping[str, Mapping[str, Tensor]]) -> dict[str, dict[str, float]]:
    """Each jackknife group's sums as floats for :func:`fit_residual_calibration` (one sync)."""
    names = {gid: list(sums) for gid, sums in total.items()}
    flat = [total[gid][n].to(torch.float64).reshape(()) for gid, ns in names.items() for n in ns]
    if not flat:
        return {gid: {} for gid in total}
    values = iter(torch.stack(flat).cpu().tolist())
    return {gid: {n: next(values) for n in ns} for gid, ns in names.items()}
