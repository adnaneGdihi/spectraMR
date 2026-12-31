"""The files of one live reconstruction session: k-space in, the predicted volume out.

The session is written as an ``.h5`` that ``spectramr infer``'s own loader serves: ``kspace``
``(slice, coil, H, W)`` and the 1-D ``mask`` over phase.
``readout_axis`` says whether the arm's readout is ``first`` (H) or ``last`` (W).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.core.native_extension import extension_for
from spectramr.data.plane.writers.service import WRITER
from spectramr.infrastructure.physics.fft_ops import fft1c, ifft1c

READOUT_AXES = ("first", "last")
#: What to do with a readout encoded larger than it is reconstructed.
OVERSAMPLING = ("remove", "keep")

#: The one subject of a session, in the file-name form the m4raw identity parser reads.
SESSION_SUBJECT = "9000000000"


class ReadoutOversamplingUnsettledError(ValueError):
    """An oversampled scan arrived and nothing says which field of view the arm was trained on."""


def _checked_axis(readout_axis: str) -> str:
    if readout_axis not in READOUT_AXES:
        raise ValueError(f"readout_axis must be one of {READOUT_AXES}, got {readout_axis!r}")
    return readout_axis


def readout_kspace(grid: Any, oversampling: str | None) -> np.ndarray:
    """``grid.kspace`` ``(coil, phase, readout)`` as the arm is to see it.

    With an oversampled readout, ``remove`` cuts the extra field of view off in the image domain
    along the readout alone and ``keep`` passes it as acquired. Phase encoding is left as
    acquired, so unsampled lines stay zero.

    Raises:
        ReadoutOversamplingUnsettledError: the readout is oversampled and ``oversampling`` is None.
        ValueError: a sampled line has a partial readout, the reconstructed matrix is larger than
            the encoded one, or ``oversampling`` is unknown.
    """
    if oversampling not in (None, *OVERSAMPLING):
        raise ValueError(
            f"readout oversampling must be one of {OVERSAMPLING}, got {oversampling!r}"
        )
    (ry, rx), (ny, nx) = grid.recon_matrix, grid.kspace.shape[-2:]
    if ry > ny or rx > nx:
        raise ValueError(f"the recon matrix {(ry, rx)} is larger than the encoded {(ny, nx)}")
    if not grid.sampled[grid.sampled.any(axis=1)].all():
        raise ValueError("partial readout (asymmetric echo) is not served to a checkpoint")
    if rx == nx or oversampling == "keep":
        return grid.kspace
    if oversampling is None:
        raise ReadoutOversamplingUnsettledError(
            f"the readout is encoded on {nx} samples and reconstructed on {rx}: give "
            "--readout-oversampling. 'remove' for an arm trained on images cropped to the recon "
            "matrix or on files without oversampling; 'keep' for an arm trained on raw fastMRI files."
        )
    start = nx // 2 - rx // 2
    image = ifft1c(torch.from_numpy(grid.kspace), dim=-1)[..., start : start + rx]
    return fft1c(image, dim=-1).numpy()


def volume_members(grids: Sequence[Any]) -> list[list[int]]:
    """The indices of the grids of each volume, slices in order: grids that differ in the slice
    counter alone are one volume."""
    volumes: dict[tuple[int, ...], list[int]] = {}
    for i, grid in enumerate(grids):
        volumes.setdefault(tuple(grid.counters[1:]), []).append(i)
    return list(volumes.values())


def volume_kspace(
    grids: Sequence[Any], readout_axis: str, oversampling: str | None = None
) -> np.ndarray:
    """``(slice, coil, H, W)`` of the grids of one volume, in slice order, with the readout on
    ``readout_axis``.

    Raises:
        ValueError: the slices differ in shape, or a grid cannot be served (:func:`readout_kspace`).
    """
    first = _checked_axis(readout_axis) == "first"
    kspace = np.empty(0)
    for s, grid in enumerate(grids):
        if grid.kspace.shape != grids[0].kspace.shape:
            raise ValueError("the slices of a volume differ in matrix or channel count")
        plane = readout_kspace(grid, oversampling)
        plane = plane.swapaxes(-1, -2) if first else plane
        if s == 0:
            kspace = np.empty((len(grids), *plane.shape), plane.dtype)
        kspace[s] = plane
    return kspace


def write_kspace_input(
    path: Path, grids: Sequence[Any], readout_axis: str, oversampling: str | None = None
) -> Path:
    """Write the grids of one volume, in slice order, as an ``.h5`` the k-space loaders serve.

    Raises:
        ValueError: the slices differ in sampled lines, or as :func:`volume_kspace`.
    """
    kspace = volume_kspace(grids, readout_axis, oversampling)
    lines = grids[0].sampled.any(axis=1)
    for grid in grids:
        if not np.array_equal(grid.sampled.any(axis=1), lines):
            raise ValueError("the slices of a volume differ in their sampled lines")
    WRITER.write_arrays(path, {"kspace": kspace, "mask": lines.astype(np.float32)})
    return path


def write_session_input(
    directory: Path,
    contrast: str,
    grids: Sequence[Any],
    readout_axis: str,
    oversampling: str | None = None,
) -> Path:
    """:func:`write_kspace_input` under the session's one subject, as an inference input."""
    path = Path(directory) / f"{SESSION_SUBJECT}_{contrast}01.h5"
    return write_kspace_input(path, grids, readout_axis, oversampling)


def read_session_volume(path: str | Path, slices: int, readout_axis: str) -> np.ndarray:
    """The written prediction ``(1, H, W, slice)`` as ``(slice, phase, readout)``.

    Raises:
        ValueError: it is not a one-channel volume of ``slices`` slices.
    """
    path = Path(path)
    load = extension_for("spectramr serve", ("load",)).load
    volume = np.asarray(load(path, key="data" if path.suffix == ".h5" else None).array)
    if volume.ndim != 4 or volume.shape[0] != 1 or volume.shape[-1] != slices:
        raise ValueError(
            f"serve returns one-channel images of {slices} slice(s); the arm wrote {volume.shape}"
        )
    axes = (2, 1, 0) if _checked_axis(readout_axis) == "first" else (2, 0, 1)
    return volume[0].transpose(axes)
