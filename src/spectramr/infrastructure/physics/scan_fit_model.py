"""The residual of :func:`~spectramr.infrastructure.physics.scan_fit.fit_scans` and its derivatives."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from spectramr.infrastructure.physics.differentiable_scan import (
    Faults,
    NotPlayableError,
    Readouts,
    Slice,
    scan_kspace,
)
from spectramr.infrastructure.physics.scan_unknowns import UNKNOWNS, ScanState

if TYPE_CHECKING:
    from spectramr.infrastructure.physics.scan_fit import MeasuredScan

__all__ = ["Layout", "Stage"]

#: Tangents carried at once: time against memory.
_CHUNK = 8


class Layout:
    """Where each unknown of each scan sits in the vector of all unknowns; None for a scan without it."""

    def __init__(self, names: Sequence[str], scans: Sequence[tuple[Readouts, int]]) -> None:
        if unknown := sorted(set(names) - set(UNKNOWNS)):
            raise ValueError(f"unknowns {unknown} are not of {sorted(UNKNOWNS)}")
        if len(set(names)) < len(names):
            raise ValueError(f"an unknown is named twice in {list(names)}")
        self.at: dict[str, list[slice | None]] = {}
        self.size = 0
        for name in names:
            row = UNKNOWNS[name]
            if row.shared:
                self.at[name] = [self._take(row.count(1))]
                continue
            self.at[name] = [self._take(row.count(n)) if row.fits(r) else None for r, n in scans]
            if not any(self.at[name]):
                raise NotPlayableError(f"none of the scans has the unknown {name!r}")

    def _take(self, count: int) -> slice:
        self.size += count
        return slice(self.size - count, self.size)

    def sizes(self, like: torch.Tensor) -> torch.Tensor:
        """What each number of the vector is worth in its unit."""
        out = like.new_empty(self.size)
        for name, places in self.at.items():
            size = like.new_tensor(UNKNOWNS[name].size)
            for at in filter(None, places):
                out[at] = size.repeat((at.stop - at.start) // len(size))
        return out

    def of(self, scan: int) -> dict[str, slice]:
        """The unknowns that ``scan`` depends on."""
        found = {n: p[0 if UNKNOWNS[n].shared else scan] for n, p in self.at.items()}
        return {n: at for n, at in found.items() if at is not None}


@dataclass(frozen=True)
class _Part:
    """The samples of one scan within a share of k-space: data over the noise, and the lines of each
    group counted within the part."""

    data: torch.Tensor
    base: ScanState


class Stage:
    """The fit of the samples in the central ``share`` of k-space along both axes."""

    def __init__(
        self, scans: Sequence[MeasuredScan], one: Slice, layout: Layout, sizes: torch.Tensor,
        cells: torch.Tensor, matrix: tuple[int, int], share: float,
    ) -> None:  # fmt: skip
        self.layout, self.sizes, self.cells = layout, sizes, cells
        self.parts = [self._part(s, one, matrix, share) for s in scans]

    @staticmethod
    def _part(scan: MeasuredScan, one: Slice, matrix: tuple[int, int], share: float) -> _Part:
        lines, samples = (
            (k.abs() <= share * k.abs().max()).nonzero()[:, 0]
            for k in (scan.reads.ky, scan.reads.kx)
        )
        place = torch.full_like(scan.reads.echo, -1)
        place[lines] = torch.arange(len(lines), device=lines.device)
        groups = tuple(at[at >= 0] for at in (place[g] for g in scan.groups))
        data = scan.kspace.to(torch.complex64)[:, lines][:, :, samples] / scan.noise_sd
        reads = scan.reads.part(lines, samples)
        return _Part(data, ScanState(one, reads, matrix, Faults(groups=groups)))

    def state(self, scan: int, v: torch.Tensor, **own: torch.Tensor) -> ScanState:
        """The scan at the unknowns ``v``, of which ``own`` replaces some by name."""
        found = self.parts[scan].base
        for name, at in self.layout.of(scan).items():
            found = UNKNOWNS[name].apply(found, own.get(name, v[at]) * self.sizes[at])
        return found

    def carried(self, v: torch.Tensor, before: Stage | None) -> torch.Tensor:
        """``v`` with the groups that had no line ``before`` in the pose of the nearest group that had."""
        out = v.clone()
        for name, places in self.layout.at.items():
            if before is None or not UNKNOWNS[name].per_group:
                continue
            for part, at in zip(before.parts, places, strict=True):
                assert at is not None  # every scan has its groups
                held = [g for g, lines in enumerate(part.base.faults.groups) if len(lines)]
                rows = v[at].view(len(part.base.faults.groups), -1)
                near = [min(held, key=lambda h, g=g: abs(h - g)) for g in range(len(rows))]
                out[at] = rows[near].flatten()
        return out

    def _played(self, now: ScanState) -> torch.Tensor:
        return scan_kspace(now.one, now.reads, now.faults, matrix=now.matrix, cells=self.cells)

    def _group(self, now: ScanState, g: int) -> ScanState:
        """Only the lines of group ``g``, in its pose."""
        lines, faults = now.faults.groups[g], now.faults
        drift = None if faults.drift_hz is None else faults.drift_hz[lines]
        here = (torch.arange(len(lines), device=lines.device),)
        alone = replace(faults, drift_hz=drift, poses=faults.poses[g : g + 1], groups=here)
        return replace(now, reads=now.reads.part(lines), faults=alone)

    @staticmethod
    def _gain(model: torch.Tensor, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The complex gain that brings ``model`` nearest ``data``, and the energy of the model."""
        energy = model.abs().square().sum().clamp_min(1e-20)
        return (model.conj() * data).sum() / energy, energy

    def cost(self, v: torch.Tensor) -> torch.Tensor:
        total = v.square().sum()
        for i, part in enumerate(self.parts):
            model = self._played(self.state(i, v))
            total = (
                total + (self._gain(model, part.data)[0] * model - part.data).abs().square().sum()
            )
        return total

    def _tangents(self, scan: int, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(columns, places)``: the derivative ``[n, C, L, N]`` of the scan along its unknowns, and where
        they sit in ``v``. A pose changes only the lines of its group, so only these are played for it."""
        base, columns, places = self.parts[scan].base, [], []

        def along(name: str, at: slice, rows: slice, group: int | None = None) -> torch.Tensor:
            # Only this unknown carries a tangent: a zero one costs as much as another.
            def of(own: torch.Tensor) -> torch.Tensor:
                now = self.state(scan, v, **{name: own})
                return self._played(now if group is None else self._group(now, group))

            eye = torch.eye(at.stop - at.start, dtype=v.dtype, device=v.device)
            push = torch.func.vmap(
                lambda t: torch.func.jvp(of, (v[at],), (t,))[1], chunk_size=_CHUNK
            )
            return push(eye[rows])

        for name, at in self.layout.of(scan).items():
            places.append(torch.arange(at.start, at.stop, device=v.device))
            if not UNKNOWNS[name].per_group:
                columns.append(along(name, at, slice(None)))
                continue
            groups = base.faults.groups
            size = (at.stop - at.start) // len(groups)
            for g, lines in enumerate(groups):
                out = torch.zeros(
                    (size, *self.parts[scan].data.shape), dtype=torch.complex64, device=v.device
                )
                if len(lines):
                    out[:, :, lines] = along(name, at, slice(g * size, (g + 1) * size), g)
                columns.append(out)
        return torch.cat(columns), torch.cat(places)

    def normal(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The curvature and the slope of half the cost, in double precision."""
        curve, slope = torch.eye(len(v), dtype=torch.float64, device=v.device), v.double()
        for i, part in enumerate(self.parts):
            model = self._played(self.state(i, v))
            gain, energy = self._gain(model, part.data)
            d, at = self._tangents(i, v)
            m, d = model.flatten().to(torch.complex128), d.flatten(1).to(torch.complex128)
            data = part.data.flatten().to(torch.complex128)
            # The gain follows the model: the derivative of the quotient in _gain.
            turned = (d.conj() @ data - gain * 2.0 * (d @ m.conj()).real) / energy
            j = turned[:, None] * m + gain * d
            curve[at[:, None], at] += (j.conj() @ j.mT).real
            slope = slope.index_add(0, at, (j.conj() @ (gain * m - data)).real)
        return curve, slope
