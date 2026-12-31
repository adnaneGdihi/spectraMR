"""From k-space back to the scanner: the settings, field errors, gradient errors and movement that explain
measured scans of a known object, with an error bar for each.

A maximum a posteriori fit (Levenberg-Marquardt) of :func:`differentiable_scan.scan_kspace` to samples in
units of their noise. Every unknown has a size to expect (``scan_unknowns``); its error bar over that size
says how much of it the data told, so an unknown that no scan constrains comes back marked and not as a
number. The error bars are those of the model linearised at the answer: they do not cover what it leaves out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

from spectramr.infrastructure.physics.differentiable_scan import (
    Readouts,
    Slice,
    refuse_unplayed,
)
from spectramr.infrastructure.physics.scan_fit_model import Layout, Stage
from spectramr.infrastructure.physics.scan_unknowns import UNKNOWNS, ScanState

__all__ = ["Estimate", "MeasuredScan", "ScanFit", "fit_scans", "probabilities"]

#: An unknown is told by the data when its error bar is below this share of the size to expect, and its
#: value is within ``FAR`` such sizes: farther out the fit has left the range it was made for.
TOLD, FAR = 0.5, 5.0
#: Fall of the squared residual, in units of the noise, below which a further step tells nothing.
_GAIN = 0.1


@dataclass(frozen=True)
class MeasuredScan:
    """``kspace`` ``[C, L, N]`` of the lines ``reads`` plays, ``noise_sd`` of the real or imaginary part of
    a sample, and the ``groups`` of lines in which the patient is taken to lie still."""

    kspace: torch.Tensor
    reads: Readouts
    noise_sd: float
    groups: tuple[torch.Tensor, ...]


class Estimate(NamedTuple):
    """Values of one unknown of one scan (or of all), their error bars, both in ``units``, and whether the
    data told each value."""

    value: torch.Tensor
    error: torch.Tensor
    told: torch.Tensor
    units: tuple[str, ...]
    names: tuple[str, ...]


@dataclass(frozen=True)
class ScanFit:
    """``estimates`` by unknown, one entry for a shared unknown and one a scan otherwise, None for a scan
    that does not have it. ``misfit`` is the mean squared residual of a real number over the noise, before
    and after: 1 is noise alone. ``states`` are the scans with the answers put in; ``cost`` and ``volume``
    are for :func:`probabilities`."""

    estimates: Mapping[str, tuple[Estimate | None, ...]]
    misfit: tuple[float, float]
    states: tuple[ScanState, ...]
    cost: float
    volume: float


def fit_scans(
    scans: Sequence[MeasuredScan],
    one: Slice,
    unknowns: Sequence[str],
    *,
    matrix: tuple[int, int],
    stages: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    iterations: int = 12,
) -> ScanFit:
    """The ``unknowns`` (names of ``UNKNOWNS``) that explain ``scans`` of the object and fields ``one``.

    Each scan also has an unknown complex gain. ``stages``: shares of k-space fitted in turn, since a
    movement of more than a voxel has no slope to follow in the outer lines until the centre has set it
    about right. Lines that come in later start from the pose of those read next to them.
    """
    layout = Layout(unknowns, [(s.reads, len(s.groups)) for s in scans])
    cells = (one.pd.flatten() != 0).nonzero()[:, 0]
    for scan in scans:
        refuse_unplayed(one, scan.reads, cells)
    sizes = layout.sizes(one.t1_ms)
    theta = torch.zeros_like(sizes)

    def stage(share: float) -> Stage:
        return Stage(scans, one, layout, sizes, cells, matrix, share)

    with torch.no_grad():
        full = stage(1.0)
        first = full.cost(theta)
        if not first.isfinite():
            raise ValueError("the scan of this object is not finite")
        before = None
        for share in stages:
            now = full if share == 1.0 else stage(share)
            theta = _descend(now.carried(theta, before), now, iterations)
            before = now
        curve, _ = full.normal(theta)
        last = float(full.cost(theta))
        samples = 2 * sum(s.kspace.numel() for s in scans)
        was, after = float(first) / samples, last / samples
        # What the model cannot explain widens the error bars.
        error = (torch.linalg.inv(curve).diagonal() * max(after, 1.0)).sqrt().to(theta)
        return ScanFit(
            estimates={
                name: tuple(
                    None if at is None else _estimate(name, theta[at], error[at], sizes[at])
                    for at in places
                )
                for name, places in layout.at.items()
            },
            misfit=(was, after),
            states=tuple(full.state(i, theta) for i in range(len(scans))),
            cost=last,
            volume=float(torch.linalg.slogdet(curve)[1]),
        )


def probabilities(fits: Sequence[ScanFit]) -> list[float]:
    """The probability of each of ``fits`` of the same scans, one of them being right: Laplace's
    approximation of the evidence, equal before the data. Misfit that even the best leaves is the model's
    and not the candidates', so it flattens all of them alike."""
    excess = max(min(f.misfit[1] for f in fits), 1.0)
    scores = torch.tensor([-0.5 * (f.cost / excess + f.volume) for f in fits], dtype=torch.float64)
    return torch.softmax(scores, dim=0).tolist()


def _estimate(name: str, v: torch.Tensor, error: torch.Tensor, size: torch.Tensor) -> Estimate:
    row = UNKNOWNS[name]
    told = (error < TOLD) & (v.abs() < FAR)
    parts = (part.view(-1, len(row.size)) for part in (v * size, error * size, told))
    units = row.unit if isinstance(row.unit, tuple) else (row.unit,) * len(row.names)
    return Estimate(*parts, units, row.names)


def _descend(theta: torch.Tensor, stage: Stage, iterations: int) -> torch.Tensor:
    """Levenberg-Marquardt: a step is kept when it lowers the cost, else it is shortened."""
    now, damping = float(stage.cost(theta)), 1e-3
    for _ in range(iterations):
        curve, slope = stage.normal(theta)
        gained = 0.0
        for _ in range(8):
            step = torch.linalg.solve(curve + damping * torch.diag(curve.diagonal()), -slope)
            tried = theta + step.to(theta)
            if (then := float(stage.cost(tried))) < now:
                gained, theta, now = now - then, tried, then
                damping = max(damping / 5.0, 1e-9)
                break
            damping *= 5.0
        if gained < max(_GAIN, 1e-5 * now):
            break
    return theta
