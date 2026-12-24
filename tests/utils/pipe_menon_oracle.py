"""The dense-solver Pipe-Menon prefix DCF the NUFFT owner's ``prefix_dcf`` replaced: the drift oracle.

A dense-free Kaiser-Bessel kernel in grid cells, as a sparse matrix; the native solver uses
the NUFFT grid's kernel, so the two agree in shape and not in bits (owner ruling 2026-12-09).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

#: Rows of the sparse kernel built per chunk; bounds the dense distance block.
_KERNEL_CHUNK = 1024


@dataclass(frozen=True)
class DenseSolverConstants:
    """The retired dense solver's kernel and fixed-point constants."""

    kernel_width: float = 4.0
    beta: float = 13.9
    num_iters: int = 25
    eps: float = 1e-6

    def kb_kernel(self, distance: Tensor) -> Tensor:
        """Kaiser-Bessel kernel at ``distance``, zero outside the support."""
        ratio = (2.0 * distance / self.kernel_width).clamp(max=1.0)
        kb = torch.special.i0(self.beta * torch.sqrt((1.0 - ratio.pow(2)).clamp(min=0.0)))
        return torch.where(2.0 * distance <= self.kernel_width, kb, torch.zeros_like(kb))


def sparse_kernel(grid_traj: Tensor, dcf_solver) -> tuple[Tensor, Tensor, Tensor]:
    """``(row, col, value)`` of the gridding kernel between samples, in grid-cell distances.

    Samples are sorted by their first coordinate, so a chunk's neighbours lie in one
    contiguous window of the sorted order; the dense ``[N, N]`` matrix is never formed.
    """
    pts = grid_traj.transpose(0, 1).to(torch.float64)
    reach = dcf_solver.kernel_width / 2.0
    order = torch.argsort(pts[:, 0])
    sorted_pts = pts[order]
    xs = sorted_pts[:, 0].contiguous()
    rows, cols, vals = [], [], []
    for start in range(0, xs.numel(), _KERNEL_CHUNK):
        chunk = sorted_pts[start : start + _KERNEL_CHUNK]
        lo = int(torch.searchsorted(xs, chunk[0, 0] - reach))
        hi = int(torch.searchsorted(xs, chunk[-1, 0] + reach, right=True))
        dist = torch.cdist(chunk, sorted_pts[lo:hi])
        r, c = torch.nonzero(dist <= reach, as_tuple=True)
        rows.append(order[start + r])
        cols.append(order[lo + c])
        vals.append(dcf_solver.kb_kernel(dist[r, c]))
    return torch.cat(rows), torch.cat(cols), torch.cat(vals)


def torch_prefix_dcf(grid_traj: Tensor, prefix_lengths: Tensor, dcf_solver) -> Tensor:
    """``[T, N]`` Pipe-Menon weights solved separately on each prefix ``[:prefix_lengths[t]]``.

    ``grid_traj`` is ``[2, N]`` in grid cells, the unit ``dcf_solver.kernel_width`` is in.
    The fixed point and its constants are :class:`DenseSolverConstants`'s; only the kernel is sparse.
    """
    n = grid_traj.shape[-1]
    rows, cols, vals = sparse_kernel(grid_traj, dcf_solver)
    # Sorted by the later endpoint, a prefix's kernel entries are a prefix of these arrays.
    last, order = torch.sort(torch.maximum(rows, cols))
    rows, cols, vals = rows[order], cols[order], vals[order]
    out = torch.zeros(prefix_lengths.numel(), n, dtype=torch.float32)
    for t, kept in enumerate(prefix_lengths.tolist()):
        nnz = int(torch.searchsorted(last, kept))
        r, c, v = rows[:nnz], cols[:nnz], vals[:nnz]
        weights = torch.ones(kept, dtype=torch.float64)
        for _ in range(dcf_solver.num_iters):
            density = torch.zeros_like(weights).index_add_(0, r, v * weights[c])
            weights = weights / density.clamp(min=dcf_solver.eps)
        out[t, :kept] = (weights / weights.mean().clamp(min=1e-12)).float()
    return out
