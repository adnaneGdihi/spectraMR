"""A scan with its faults taken out, by solving for the patient and not by touching the image.

With the settings, fields and faults of :func:`scan_fit.fit_scans` the scan is linear in the proton density,
so the density whose faulty scan comes nearest the measured samples is a least-squares problem, and playing it
again without the faults gives the scan as it should have been. What the faults made unmeasurable (a gap
between turned lines) is not found but kept small by the regularisation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from spectramr.infrastructure.physics.differentiable_scan import Faults, scan_kspace
from spectramr.infrastructure.physics.scan_fit import MeasuredScan
from spectramr.infrastructure.physics.scan_unknowns import ScanState
from spectramr.infrastructure.physics.tangent_cg import cg_data_consistency

__all__ = ["CorrectedScan", "corrected_scan"]


@dataclass(frozen=True)
class CorrectedScan:
    """``density`` ``[H, W]``, complex, in the scale of the measurement; ``kspace`` ``[C, L, N]`` of the same
    lines without the faults; ``misfit`` as :class:`ScanFit` counts it."""

    density: torch.Tensor
    kspace: torch.Tensor
    misfit: float


def _filled(maps: torch.Tensor, value: float) -> torch.Tensor:
    return torch.where(maps > 0, maps, value)


def corrected_scan(
    scan: MeasuredScan, found: ScanState, *, iterations: int = 20, damping: float = 1e-3
) -> CorrectedScan:
    """``found`` is one of ``ScanFit.states``. Its fields stay, its ``faults`` are what is taken out: with the
    movement the patient is also put where the maps have it.

    ``damping`` weighs the size of the density against the misfit, relative to the largest share of a sample
    in it.
    """
    # Everywhere, not only where the maps have tissue: a density that belongs elsewhere should show.
    body = replace(
        found.one, t1_ms=_filled(found.one.t1_ms, 1000.0), t2_ms=_filled(found.one.t2_ms, 100.0)
    )

    def played(density: torch.Tensor, faults: Faults | None) -> torch.Tensor:
        return scan_kspace(replace(body, pd=density), found.reads, faults, matrix=found.matrix)

    def faulty(density: torch.Tensor) -> torch.Tensor:
        return played(density, found.faults) / scan.noise_sd

    zero = torch.zeros_like(body.t1_ms, dtype=torch.complex64)
    _, back = torch.func.vjp(faulty, zero)  # linear, so the place does not matter

    def adjoint(k: torch.Tensor) -> torch.Tensor:
        return back(k)[0]

    data = scan.kspace.to(torch.complex64) / scan.noise_sd
    with torch.no_grad():
        weight = damping * _largest(lambda p: adjoint(faulty(p)), adjoint(data))
        density = cg_data_consistency(
            zero, faulty, adjoint, data, n_iter=iterations, lam=weight, tol=None
        )
        residual = torch.view_as_real(faulty(density) - data)
        return CorrectedScan(density, played(density, None), float(residual.square().mean()))


def _largest(normal: Callable[[torch.Tensor], torch.Tensor], start: torch.Tensor) -> torch.Tensor:
    """About the largest eigenvalue, by three power steps: only the size of the damping hangs on it."""
    v = start / start.norm().clamp_min(1e-20)
    for _ in range(3):
        w = normal(v)
        size = w.norm()
        v = w / size.clamp_min(1e-20)
    return size
