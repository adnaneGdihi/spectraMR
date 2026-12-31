"""What one simulated acquisition yields: its coil k-space, the lesion's visibility in its images and
the map targets on the image grid. All data is SIMULATED."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.core.metrics.lesion_visibility import lesion_cnr
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.physics.resolution_adjoint import kspace_downsample, zero_pad

__all__ = [
    "Acquisition",
    "Applied",
    "Timing",
    "acquisition_vector",
    "band",
    "low_pass",
    "map_targets",
    "on_grid",
    "unit_coils",
    "unshaded",
    "visibility",
]


class Timing(NamedTuple):
    """The contrast of one scan, as its sequence plays it. ``ti_ms`` 0: no inversion."""

    tr_ms: float
    te_ms: float
    ti_ms: float
    flip_deg: float
    echo_train: int


def unit_coils(coils: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[C, H, W]`` maps of unit norm, so that they times the combined image are what was measured,
    and the root sum of squares they had."""
    rss = coils.abs().square().sum(0, keepdim=True).sqrt()
    return coils / rss.clamp_min(1e-6), rss


def unshaded(image: torch.Tensor, rss: torch.Tensor) -> torch.Tensor:
    """``image`` ``[..., H, W]``, combined with :func:`unit_coils`, without the receive shading ``rss``."""
    return image / rss.clamp_min(1e-6)


@dataclass(frozen=True)
class Applied:
    """What one repetition of the input scan was played and received with, as the library's objects."""

    errors: Any
    echo: Any
    receive_band: Any
    interference: Any
    duration_s: float

    @classmethod
    def of(cls, scanner: Any, receiver: Any, seq: Any) -> Applied:
        """``scanner`` played ``seq`` and ``receiver`` took its samples."""
        shifted = scanner.echo or receiver.echo
        return cls(
            scanner.errors, shifted, receiver.receive_band, receiver.interference, float(seq.duration_s)
        )


class Acquisition(NamedTuple):
    """One protocol's zero-filled and full coil k-space, ``[coils, y, x]``."""

    measured: torch.Tensor
    reference: torch.Tensor
    mask: torch.Tensor
    coils: torch.Tensor
    b_value: float
    noise_std: torch.Tensor
    #: Acquired matrix: one number, or ``(y, x)``.
    matrix: int | tuple[int, int]
    timing: Timing
    #: Root sum of squares of the coils' true maps where ``coils`` were scaled to 1: the receive
    #: shading left in every image. None: the coils came that way.
    shading: torch.Tensor | None = None
    #: One row a repetition; empty for a kind of scan that keeps none.
    applied: tuple[Applied, ...] = ()

    @property
    def served_noise(self) -> torch.Tensor:
        """``noise_std`` in the k-space on the item's grid, which :func:`on_grid` scales."""
        return self.noise_std * gain_on_grid(self.measured.shape[-1], self.matrix)

    def combine(self, kspace: torch.Tensor) -> torch.Tensor:
        return (self.coils.conj() * ifft2c(kspace)).sum(0, keepdim=True).abs()

    def with_unit_coils(self) -> Acquisition:
        coils, rss = unit_coils(self.coils)
        return self._replace(coils=coils, shading=rss)

    def resolved(self) -> torch.Tensor:
        """The noise-free image at the resolution the scan acquires."""
        return self.combine(low_pass(self.reference, self.matrix))


def band(n: int, m: int) -> slice:
    """The central ``m`` of ``n`` k-space samples."""
    return slice(n // 2 - m // 2, n // 2 - m // 2 + m)


def line_mask(
    lines: torch.Tensor, n: tuple[int, int], m: tuple[int, int], device: torch.device
) -> torch.Tensor:
    """``[1, *n]``, 1 at the measured ``lines`` of an ``m`` scan in the centre of the ``n`` grid."""
    mask = torch.zeros((1, *n), device=device)
    rows, cols = (band(a, b) for a, b in zip(n, m, strict=True))
    mask[0, lines + rows.start, cols] = 1.0
    return mask


def low_pass(kspace: torch.Tensor, m: int | tuple[int, int]) -> torch.Tensor:
    """``kspace`` with only its central ``m`` samples of each axis."""
    ny, nx = kspace.shape[-2:]
    size = pair(m)
    return kspace if size == (ny, nx) else zero_pad(kspace_downsample(kspace, size), (ny, nx))


def on_grid(lines: torch.Tensor, index: torch.Tensor, n: int | tuple[int, int]) -> torch.Tensor:
    """``lines`` ``(coil, line, m)`` at the rows ``index`` of an ``n x n`` k-space, 0 elsewhere, at the intensity and position of
    a scan of ``n`` samples over the same field of view."""
    m = lines.shape[-1]
    if isinstance(n, tuple):  # not square: every protocol acquires the grid itself
        kspace = lines.new_zeros((lines.shape[0], *n))
        kspace[:, index] = lines
        return kspace
    kspace = lines.new_zeros((lines.shape[0], n, n))
    if m != n:
        # The centre voxels of the two grids are half a voxel difference apart.
        k = torch.arange(m, device=lines.device) - m // 2
        ramp = torch.exp(-2j * math.pi * k * (0.5 / m - 0.5 / n)).to(lines.dtype)
        lines = lines * ramp * ramp[index][:, None] * gain_on_grid(n, m)
    rows = index + band(n, m).start
    kspace[:, rows, band(n, m)] = lines
    return kspace


def gain_on_grid(columns: int, m: int | tuple[int, int]) -> float:
    """What :func:`on_grid` multiplies the samples of an ``m`` scan by, their noise included."""
    return columns / pair(m)[-1]


def pooled(maps: Any, values: torch.Tensor) -> torch.Tensor:
    """``[1, n, n]``: ``values`` of the object grid averaged onto the image grid."""
    return F.avg_pool2d(values[None], maps.oversample)


def visibility(maps: Any, images: torch.Tensor, noise_std: torch.Tensor) -> torch.Tensor:
    """``[N_c]``: the lesion's contrast-to-noise ratio in each fully sampled image."""
    lesion, head = (pooled(maps, a) for a in (maps.lesion, (maps.pd > 0).float()))
    return lesion_cnr(images, lesion, head, noise_std)


def acquisition_vector(
    scans: list[Acquisition], maps: Any, field_t: float, scale: torch.Tensor, columns: int
) -> torch.Tensor:
    """``[N_c, 12]`` float32, one row a scan: TR, TE, TI (s; 0: no inversion), flip angle (rad),
    b / 1000 (s/mm^2), voxel y, x, z (mm), field (T) and its log10, the noise per sample of the
    k-space on the item's grid of ``columns`` over its scale, and the echo train length / 100."""
    rows = [
        [
            s.timing.tr_ms * 1e-3, s.timing.te_ms * 1e-3, s.timing.ti_ms * 1e-3,
            math.radians(s.timing.flip_deg), s.b_value * 1e-3, maps.fov_mm[0] / pair(s.matrix)[0],
            maps.fov_mm[1] / pair(s.matrix)[1], maps.slice_mm, field_t, math.log10(field_t), 0.0,
            s.timing.echo_train / 100,
        ]
        for s in scans
    ]  # fmt: skip
    out = torch.tensor(rows, dtype=torch.float32, device=scale.device)
    out[:, 10] = torch.stack([s.noise_std * gain_on_grid(columns, s.matrix) for s in scans]) / scale
    return out


def map_targets(
    maps: Any, scale: torch.Tensor, shading: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """The maps on the image grid, averaged with PD as weight; PD in the images' scale and with their
    receive ``shading``, which no image separates from it.

    ``map_mask`` keeps voxels at least half of whose cells give signal and have a sourced ADC.
    """
    if not maps.adc_known:
        raise ValueError("scanner_twin.item: session needs an anatomy with a sourced ADC")

    def pool(a: torch.Tensor) -> torch.Tensor:
        return pooled(maps, a)

    known = ((maps.pd > 0) & (maps.adc > 0)).float()
    weight = maps.pd * known
    total = pool(weight).clamp_min(1e-9)
    mask = (pool(known) >= 0.5).float()
    means = {
        name: pool(weight * getattr(maps, name)) / total * mask
        for name in ("t1_ms", "t2_ms", "adc")
    }
    pd = total / pool(known).clamp_min(1e-9) / scale * mask
    return {**means, "pd": pd if shading is None else pd * shading, "map_mask": mask}
