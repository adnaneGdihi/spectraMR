"""The k-space volumes of a raw scan (Bruker, Philips, GE, Siemens TWIX, ISMRMRD).

Lines are placed by the labels of :mod:`.lines`; the averages of one line are averaged; echoes,
repetitions, cardiac phases and sets become volumes of their own; a 3-D scan is transformed along
its partitions, which become the slices. Nothing else is done: no noise adjustment, no phase
correction, no field-of-view shift.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.data.readers import read
from spectramr.data.scan_import.images import chosen
from spectramr.data.scan_import.lines import LINE_LABELS, LineLabels
from spectramr.infrastructure.physics.fft_ops import ifft1c


@dataclass(frozen=True)
class SliceGrid:
    """One slice as :func:`spectramr.data.live_exchange.readout_kspace` reads it."""

    kspace: np.ndarray  # (coil, phase, readout), centre at n // 2
    sampled: np.ndarray  # (phase, readout)
    recon_matrix: tuple[int, int]


@dataclass(frozen=True)
class RawVolume:
    name: str
    grids: list[SliceGrid]
    notes: dict[str, Any]


def _grid_size(path: Path, declared: int, steps: np.ndarray, center: int) -> int:
    """The ``declared`` matrix, or (0) the smallest that holds every step with the centre at ``n // 2``.

    Steps that run as far below the centre as above it are an odd matrix; any other an even one.
    """
    above = int(steps.max()) - center
    if declared == 0:
        return 2 * above + 1 if above == center else 2 * max(center, above + 1)
    if declared // 2 < center or declared - declared // 2 <= above:
        raise ValueError(
            f"{path}: phase-encoding steps 0..{steps.max()} about centre {center} do not fit the "
            f"{declared} it declares"
        )
    return declared


def _place(path: Path, lines: np.ndarray, at: LineLabels, pick: np.ndarray, shape: tuple) -> tuple:
    """``(slice, kz, ky, coil, readout)`` of the lines ``pick``, and how often each was measured."""
    slices, nz, ny = shape
    where = (
        at.slice[pick],
        at.step2[pick] - at.center2 + nz // 2,
        at.step1[pick] - at.center1 + ny // 2,
    )
    flat = np.ravel_multi_index(where, shape)
    if np.unique(np.stack([flat, at.average[pick]]), axis=1).shape[1] != len(flat):
        raise ValueError(
            f"{path}: a line is given twice under one average, so the labels do not tell its lines apart"
        )
    count = np.bincount(flat, minlength=slices * nz * ny)
    out = np.zeros((slices * nz * ny, *lines.shape[1:]), np.complex64)
    taken = lines if len(pick) == len(lines) else lines[pick]  # ``pick`` ascends
    torch.from_numpy(out).index_add_(0, torch.from_numpy(flat), torch.from_numpy(taken))
    if count.max() > 1:
        out /= np.maximum(count, 1)[:, None, None].astype(np.float32)
    return out.reshape(*shape, *lines.shape[1:]), count.reshape(shape)


def _partitions_to_slices(path: Path, grid: np.ndarray, count: np.ndarray) -> tuple:
    """A single slab transformed along kz; every measured ``ky`` must hold all its partitions."""
    if grid.shape[0] != 1:
        raise ValueError(f"{path}: a 3-D scan of {grid.shape[0]} slabs is not read")
    measured = count[0] > 0
    if not (measured.all(axis=0) | ~measured.any(axis=0)).all():
        raise ValueError(f"{path}: a 3-D scan undersampled along its partitions is not read")
    image = ifft1c(torch.from_numpy(grid[0]), dim=0).numpy()
    return image[:, None], np.broadcast_to(count[0].min(axis=0), (grid.shape[1], 1, grid.shape[2]))


def raw_volumes(
    path: Path, reader: str, line_order: str, volumes: str | Sequence[str]
) -> Iterator[RawVolume]:
    """The ``volumes`` of the raw file ``path``, whose reader is ``reader``.

    Raises:
        ValueError: the file does not say where its lines belong, or the scan is one of those the
            adapters do not read (EPI, partial readouts, non-Cartesian, several slabs).
    """
    record = read(path)
    lines, at = record.array.numpy(), LINE_LABELS[reader](path, record.attrs, line_order)
    ny = _grid_size(path, at.size1, at.step1, at.center1)
    nz = _grid_size(path, at.size2, at.step2, at.center2)
    shape = (int(at.slice.max()) + 1, nz, ny)
    varying = {n: v for n, v in at.volume.items() if len(np.unique(v)) > 1}
    keys = np.stack([*varying.values(), np.zeros(len(lines), np.int64)], axis=1)
    labels = {
        "_".join(f"{n}{v}" for n, v in zip(varying, key, strict=False)) or "volume": key
        for key in np.unique(keys, axis=0)
    }
    names = chosen(list(labels), volumes, path)
    for name in names:
        pick = np.flatnonzero((keys == labels[name]).all(axis=1))
        grid, count = _place(path, lines, at, pick, shape)
        if name == names[-1]:
            del record, lines  # the file's samples, before the caller works on its last volume
        if nz > 1:
            grid, count = _partitions_to_slices(path, grid, count)
        measured = count[:, 0] > 0
        if not measured.any(axis=1).all():
            raise ValueError(f"{path}: slices {np.flatnonzero(~measured.any(axis=1))} hold no line")
        kspace = np.moveaxis(grid[:, 0], 1, 2)
        slices = [
            SliceGrid(k, np.repeat(m[:, None], k.shape[-1], 1), (ny, at.recon_readout))
            for k, m in zip(kspace, measured, strict=True)
        ]
        notes = {"averages": int(count.max()), "phase_lines": int(measured[0].sum()), **at.notes}
        yield RawVolume(name, slices, notes)
        del grid, kspace, slices


__all__ = ["RawVolume", "SliceGrid", "raw_volumes"]
