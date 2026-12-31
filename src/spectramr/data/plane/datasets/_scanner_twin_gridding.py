"""The samples of a played sequence as centred Cartesian coil k-space: placed where they are read, or
gridded by the adjoint NUFFT when the trajectory is not Cartesian. All data is SIMULATED."""

from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_grid import fov_of, pair
from spectramr.config.schemas.data.scanner_twin_trajectories import is_noncartesian, readouts
from spectramr.data.plane.datasets._scanner_twin_images import image_samples
from spectramr.data.plane.datasets._scanner_twin_library import part, sequences
from spectramr.data.plane.datasets._scanner_twin_targets import on_grid
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.nufft import dispatch as nufft

__all__ = ["gridded", "is_cartesian", "play_of", "require_covered"]

#: Of the density compensation; half spokes, dense at the centre, need more than its default 10.
DENSITY_STEPS = 30

#: Steps of the least squares; twice as many change the centre of a radial brain scan by 1 %.
_STEPS = 10

#: Grid steps from the centre of k-space to the corner of its cell.
_CENTRE = math.sqrt(0.5)

#: Bytes of trajectories and weights held per process.
_LIMIT = 512 * 2**20


class _Readouts:
    """What :func:`_measure_readouts` made, the last ``_LIMIT`` bytes of it. A loader thread that asks
    for what another is making waits for it: the weights cost far more than a transform."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kept: OrderedDict[tuple, tuple[Any, Future]] = OrderedDict()

    def of(self, code: Any, key: tuple, make: Callable[[], tuple]) -> tuple:
        key = (id(code), *key)
        with self._lock:
            entry = self._kept.pop(key, None)
            if first := entry is None:
                entry = (code, Future())  # held, so that no other sequence gets its id
            self._kept[key] = entry
        made = entry[1]
        if first:
            try:
                made.set_result(make())
            except BaseException as exc:
                with self._lock:
                    self._kept.pop(key, None)
                made.set_exception(exc)
            else:
                self._drop_oldest(key)
        return made.result()

    def _drop_oldest(self, newest: tuple) -> None:
        with self._lock:
            sizes = {k: _bytes(f.result()) for k, (_, f) in self._kept.items() if f.done()}
            total = sum(sizes.values())
            for key, size in sizes.items():
                if total <= _LIMIT or key == newest:
                    return
                del self._kept[key]
                total -= size


def _bytes(made: tuple) -> int:
    return sum(t.nelement() * t.element_size() for t in made if t is not None)


_READOUTS = _Readouts()


def _forget() -> None:
    """In a forked loader worker, whose parent may have held the lock or been making an entry."""
    global _READOUTS
    _READOUTS = _Readouts()


os.register_at_fork(after_in_child=_forget)


def is_cartesian(code: Any, fov: float | tuple[float, float]) -> bool:
    return sequences()[1].is_cartesian(code, pair(fov))


def gridded(
    signal: torch.Tensor, code: Any, m: Any, n: Any, fov: Any, kept: list[int] | None = None,
    recon: str = "gridding",
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(kspace, sampled)`` of the ``(coil, sample)`` signal on ``n x n``, acquired on ``m x m``.
    ``kept`` are the ky rows used, or the spokes, interleaves or readouts of another trajectory; all by
    default. ``recon`` makes the image of a trajectory that is not Cartesian. ``sampled`` is bool
    ``(m, m)``."""
    signal = image_samples(signal, code)
    if is_cartesian(code, fov):
        kspace, sampled = sequences()[1].played_kspace(signal, code, pair(m), pair(fov))
        if kept is not None:
            rows = torch.zeros(pair(m)[0], dtype=torch.bool)
            rows[kept] = True
            sampled = sampled & rows.to(sampled.device)[:, None]
    else:  # radial, spiral or a file, which a grid that is not square refuses
        kspace, sampled = _regridded(signal, code, pair(m)[0], pair(fov)[0], kept, recon)
    kspace = torch.where(sampled, kspace, 0.0)
    rows = torch.arange(pair(m)[0], device=kspace.device)
    return on_grid(kspace, rows, n), sampled


def _regridded(
    signal: torch.Tensor, code: Any, m: int, fov: float, kept: list[int] | None, recon: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """The FFT of the image of the samples: their density-compensated adjoint NUFFT, or the least-squares
    image from zero, the smallest one that explains them. A grid point counts as sampled when a sample
    is nearest to it: elsewhere the gridded value is an interpolation, not a measurement. The field of
    view of a full trajectory is the circle in the square, so the aliases outside it are left out."""
    used, trajectory, sampled, weights = _readouts_of(code, m, fov, kept, signal.device)
    if used is not None:
        signal = signal[:, used]
    image = _RECON[recon](signal, trajectory, weights, m)
    step = torch.arange(m, device=image.device) - m // 2
    circle = step[:, None] ** 2 + step**2 <= (m / 2) ** 2
    return fft2c(image * circle), sampled


def _adjoint(signal: Any, trajectory: Any, weights: Any, m: int) -> torch.Tensor:
    return nufft.adjoint("native", (signal * weights)[None], trajectory, (m, m), norm="ortho")[0]


def _least_squares(signal: Any, trajectory: Any, weights: Any, m: int) -> torch.Tensor:
    """Each coil on its own, so that no coil map enters its k-space."""
    solvers = part("recon: least_squares", "solvers", ("solve",))
    solved = solvers.solve(
        "cg_sense_nufft", signal[:, None].contiguous(), arrays={"trajectory": trajectory},
        maps=torch.ones((1, m, m), dtype=torch.complex64, device=signal.device),
        weights=weights, max_iter=_STEPS, tol=0.0, mu=0.0,
    )  # fmt: skip
    return solved.image * m  # the solver's NUFFT is not normalised


_RECON = {"gridding": _adjoint, "least_squares": _least_squares}


def require_covered(code: Any, m: Any, fov: Any, device: Any = "cpu") -> None:
    """Refuse a sequence that does not fit the grid ``m``, before any scan is simulated.

    On the ``device`` of the scans, which then find the places of the samples computed.
    """
    if is_cartesian(code, fov):
        empty = torch.zeros((1, len(code.k)), dtype=torch.complex64, device=device)
        sequences()[1].played_kspace(empty, code, pair(m), pair(fov))
    else:
        _refuse_uncovered(code, pair(m)[0], pair(fov)[0])


def _refuse_uncovered(code: Any, m: int, fov: float) -> None:
    if float(abs(code.k[:, :2]).max()) * fov * 1e-3 > m / 2 + 0.5:
        raise ValueError(f"scanner_twin: the sequence reads beyond the k-space of a {m} matrix")
    if (gap := float((code.k[:, :2] ** 2).sum(1).min()) ** 0.5 * fov * 1e-3) > _CENTRE:
        raise ValueError(
            f"scanner_twin: the sequence misses the centre of k-space by {gap:.1f} grid steps, and so would "
            "the target; raise dwell_us or shorten what precedes the first sample"
        )


def _readouts_of(code: Any, m: int, fov: float, kept: list[int] | None, device: Any) -> tuple:
    """What gridding needs beside the samples: a target is gridded alike for every patient."""
    key = (m, fov, None if kept is None else tuple(kept), str(device))
    return _READOUTS.of(code, key, lambda: _measure_readouts(code, m, fov, kept, device))


def _measure_readouts(code: Any, m: int, fov: float, kept: list[int] | None, device: Any) -> tuple:
    """``(samples used or None, trajectory, sampled grid points, density weights)``."""
    _refuse_uncovered(code, m, fov)
    at = torch.from_numpy(code.k[:, [1, 0]]).to(device) * fov * 1e-3  # (y, x) grid steps
    used = None
    if kept is not None:
        used = torch.isin(torch.from_numpy(code.readout), torch.tensor(kept)).to(device)
        at = at[used]
    cell = (at.round().long() + m // 2).clamp(0, m - 1)
    sampled = torch.zeros((m, m), dtype=torch.bool, device=device)
    sampled[cell[:, 0], cell[:, 1]] = True
    trajectory = (at.T * (2 * math.pi / m)).float()
    # The CUDA back end has no density compensation; the trajectory comes from the host anyway.
    weights = nufft.dcf("native", trajectory.cpu(), (m, m), iterations=DENSITY_STEPS).to(device)
    # Weights are areas in grid cells: together they cover the cells that were read.
    return used, trajectory, sampled, weights * (sampled.sum() / weights.sum())


def play_of(
    scanner: Any, anatomy: str, protocol: str, preset: str, noise_seed: int, lines: list[int]
) -> tuple[str, int, list[int]]:
    """``(protocol, noise seed, lines)``. ``lines`` are ky rows; radial, spiral and a file that is not
    Cartesian keep every so many readouts."""
    config = scanner.config
    row = config.protocols[protocol]
    if is_noncartesian(row):
        step = int(config.scanners[preset].acceleration)
        lines = list(range(noise_seed % step, readouts(row, scanner.acquired(protocol)), step))
    elif row.file is not None:
        _, code = scanner.encoded(anatomy, protocol, 1.0, scanner.acquired(protocol))
        if not is_cartesian(code, fov_of(config, anatomy)):
            step = max(1, round(config.scanners[preset].acceleration))
            lines = list(range(noise_seed % step, code.readouts, step))
        elif row.recon != "gridding":
            raise ValueError(
                f"scanner_twin.protocols.{protocol}.recon: {row.file} is Cartesian; nothing reads it"
            )
    return protocol, noise_seed, lines
