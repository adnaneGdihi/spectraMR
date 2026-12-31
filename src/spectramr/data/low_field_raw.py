"""Images and noise of raw 3-D Cartesian low-field scans (single coil, one line per acquisition)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch

from spectramr.data.readers import RawRecord
from spectramr.infrastructure.physics.fft_ops import ifftnc

__all__ = ["grid_lines", "noise_over_level", "reconstruct"]

#: Regions of ``noise_over_level`` on the 38 x 150 x 136 grid of the 47 mT scans: the neck wraps
#: into the slices after 33, and the outer tenth of the rows and columns is air.
_HEAD_SLICES, _BOX_SLICES, _AIR_SLICES = slice(0, 24), slice(4, 15), slice(2, 30)
_AIR_SHARE = 0.1
_BOX_MM = 30.0


def grid_lines(record: RawRecord, shape: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """``(k-space [E2, E1, readout], acquired [E2, E1])``; raises on coils, repeats or other sizes.

    A line stored as zeros counts as acquired: the files with the noise correction hold them.
    """
    lines, (n2, n1, readout) = torch.as_tensor(record.array), shape
    if lines.ndim != 3 or lines.shape[1:] != (1, readout):
        raise ValueError(f"expected [lines, 1, {readout}], got {tuple(lines.shape)}")
    e1, e2 = (
        torch.as_tensor(
            [int(v) for v in cast(dict[str, Any], record.attrs)[f"kspace_encode_step_{i}"]]
        )
        for i in (1, 2)
    )
    if int(e1.max()) >= n1 or int(e2.max()) >= n2:
        raise ValueError(f"encode steps up to ({int(e2.max())}, {int(e1.max())}) for {(n2, n1)}")
    count = torch.zeros(n2 * n1, dtype=torch.long).index_add_(0, e2 * n1 + e1, torch.ones_like(e1))
    if int(count.max()) > 1:
        raise ValueError("a phase-encode position was acquired more than once")
    kspace = torch.zeros(n2, n1, readout, dtype=torch.complex64)
    kspace[e2, e1] = lines[:, 0].to(torch.complex64)
    return kspace, count.view(n2, n1) > 0


def reconstruct(kspace: torch.Tensor) -> torch.Tensor:
    """Complex ``[slice, readout, E1]`` image, in the order of the DICOM files of the same scan."""
    return ifftnc(kspace, (-3, -2, -1)).flip(0).transpose(1, 2)


def _correlation(z: torch.Tensor, axis: int, lags: int) -> list[float]:
    n = z.shape[axis]
    power = z.abs().square().mean()
    return [
        float((z.narrow(axis, 0, n - k) * z.narrow(axis, k, n - k).conj()).mean().real / power)
        for k in range(lags)
    ]


def noise_over_level(
    image: torch.Tensor, spacing_mm: Sequence[float], *, lags: tuple[int, int, int] = (2, 7, 7)
) -> dict[str, Any]:
    """Noise variance per component over (signal level)^2, and its correlation along each axis.

    Noise comes from the four air corners. The level is the mean magnitude of a box around the
    centre of the head: it stands for the brain mean, because these scans have no brain mask.
    """
    _, rows, cols = image.shape
    r, c = int(rows * _AIR_SHARE), int(cols * _AIR_SHARE)
    air = image[_AIR_SLICES]
    corners = torch.stack([
        air[:, a, b] for a in (slice(0, r), slice(-r, None)) for b in (slice(0, c), slice(-c, None))
    ])  # fmt: skip
    variance = corners.abs().square().mean() / 2.0
    head = image[_HEAD_SLICES].abs()
    top = torch.quantile(head.flatten()[::7], 0.99)
    centre = (head > 0.5 * top).nonzero().double().mean(0)[1:].tolist()
    half = [_BOX_MM / v for v in spacing_mm[1:]]
    box = [slice(max(0, round(m - h)), round(m + h) + 1) for m, h in zip(centre, half, strict=True)]
    level = image[_BOX_SLICES, box[0], box[1]].abs().mean()
    names = ("slice", "row", "column")
    return {
        "variance": float(variance / level.square()),
        "level": float(level),
        **{n: _correlation(corners, i + 1, lags[i]) for i, n in enumerate(names)},
    }
