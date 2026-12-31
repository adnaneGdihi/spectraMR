r"""A known local change in raw k-space, and the readout of what an estimator makes of it.

Three repetitions of one slice share the anatomy: :math:`y_1, y_2` are the two "visits" and
:math:`y_3`, which the model never reads, supplies the pattern. With :math:`r=G*F^Hy_3`, its images
smoothed by half a blob width, and blobs :math:`u_i` on a grid, blob :math:`i` has the signal
:math:`s_i=F(u_i r)` and the changed visit is

.. math::  y_2^{\delta} = y_2 + \delta\, M \textstyle\sum_i s_i,

a relative change of the anatomy's own signal, coherent across coils without coil maps. Smoothing
keeps the noise of :math:`y_3` out of the change: a denoiser would remove it and read a low gain.
The readout :math:`T_i(z)=\langle s_i, z\rangle/\lVert s_i\rVert^2` is a matched filter in units of
:math:`\delta`. The noise of :math:`y_3` is independent of both visits, so the readout cannot
correlate with the noise it measures.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch
from torch import Tensor

from spectramr.core.acquired_lines import acquirable_bins
from spectramr.core.metrics.rep_bv_ops import energy
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

__all__ = ["ChangeProbe", "ChangeProbeSpec", "build_probe"]

_TINY = 1e-20


@dataclass(frozen=True)
class ChangeProbeSpec:
    """Size and layout of the injected change (``validation.scoring.change_probe``)."""

    relative_change: float = 0.1
    blob_sigma_px: float = 3.0
    spacing_px: int = 24
    foreground: float = 0.3

    def __post_init__(self) -> None:
        if not self.relative_change > 0:
            raise ValueError(f"relative_change must be positive, got {self.relative_change}")
        if not self.blob_sigma_px > 0:
            raise ValueError(f"blob_sigma_px must be positive, got {self.blob_sigma_px}")
        if self.spacing_px < 6 * self.blob_sigma_px:
            raise ValueError(
                f"spacing_px={self.spacing_px} is below 6 * blob_sigma_px="
                f"{6 * self.blob_sigma_px:g}: neighbouring changes would overlap."
            )
        if not 0 < self.foreground < 1:
            raise ValueError(f"foreground must lie in (0, 1), got {self.foreground}")


@dataclass(frozen=True)
class ChangeProbe:
    """One batch's pattern. Blob tensors are ``[B, Ly, Lx]``; k-space is ``[B, C, H, W]``."""

    spec: ChangeProbeSpec
    reference: Tensor  # r, smoothed coil images of the unread repetition
    bins: Tensor  # [B, 1, H, W], the lines the scanner acquires
    rows: Tensor
    cols: Tensor
    active: Tensor

    @cached_property
    def signal(self) -> Tensor:
        """Sum of ``s_i`` over the active blobs."""
        return self.change(self.active)

    def inject(self, kspace: Tensor, measured: Tensor) -> Tensor:
        """``kspace`` (complex coils) with the change added on the ``measured`` bins."""
        return kspace + self.spec.relative_change * self.signal * measured

    def change(self, amplitude: Tensor) -> Tensor:
        """The change with its own ``amplitude`` ``[B, Ly, Lx]`` per blob, in k-space."""
        weight = torch.einsum("bij,ih,jw->bhw", amplitude * self.active, self.rows, self.cols)
        return fft2c(weight.unsqueeze(1) * self.reference) * self.bins

    def read(self, kspace: Tensor, norm: Tensor) -> Tensor:
        """Matched-filter readout over ``norm`` (:meth:`energies`); 0 on inactive blobs."""
        inner = (self.reference.conj() * ifft2c(kspace)).real.sum(dim=1)
        return _pool(inner, self.rows, self.cols) * self.active / norm.clamp(min=_TINY)

    def image_energy(self) -> Tensor:
        """The first of :meth:`energies` from the image alone: exact but for the edge of the band."""
        return _pool(energy(self.reference), self.rows.square(), self.cols.square())

    def energies(self, measured: Tensor, covariance: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        r"""``(over acquired bins, over measured bins, information)`` of every blob.

        The information :math:`I_i=\langle s_i, M\Sigma^{-1}s_i\rangle` bounds any unit-gain
        estimate of :math:`\delta` from two visits whose common anatomy is unknown:
        :math:`\mathrm{var}\ge 1/I_i`. The difference doubles the noise covariance, and a real
        parameter in complex noise halves the variance, so the two factors cancel.
        """
        precision = torch.linalg.inv(covariance).to(self.reference.dtype)
        full, seen, info = [], [], []
        for row in self.rows:  # one row of blobs at a time bounds the memory at Lx coil stacks
            window = (row[:, None] * self.cols[:, None, :])[None, :, None]
            s = fft2c(window * self.reference[:, None])
            power = s.real.square() + s.imag.square()
            full.append((power * self.bins[:, None]).sum(dim=(2, 3, 4)))
            kept = s * measured[:, None]
            gram = torch.einsum("blchw,bldhw->blcd", kept.conj(), kept)
            seen.append(gram.diagonal(dim1=-2, dim2=-1).real.sum(-1))
            info.append(torch.einsum("bcd,blcd->bl", precision, gram).real)
        return torch.stack(full, 1), torch.stack(seen, 1), torch.stack(info, 1)


def _pool(values: Tensor, rows: Tensor, cols: Tensor) -> Tensor:
    return torch.einsum("ih,bhw,jw->bij", rows, values, cols)


def _lowpass(like: Tensor, sigma: float) -> Tensor:
    """``[H, W]`` transfer function of a Gaussian blur of ``sigma`` pixels."""
    decay = [
        torch.exp(-2 * (torch.pi * sigma * (torch.arange(n, device=like.device) - n // 2) / n) ** 2)
        for n in like.shape[-2:]
    ]
    return decay[0][:, None] * decay[1][None]


def _axis(length: int, spec: ChangeProbeSpec, shift: Tensor) -> Tensor:
    """``[L, length]`` Gaussian windows on a grid moved by ``shift`` pixels."""
    centres = torch.arange(spec.spacing_px // 2, length, spec.spacing_px, device=shift.device)
    offset = torch.arange(length, device=shift.device)[None] - (centres + shift)[:, None]
    return torch.exp(-0.5 * (offset / spec.blob_sigma_px).square())


def build_probe(
    reference_kspace: Tensor, spec: ChangeProbeSpec, *, shift: Tensor | None = None
) -> ChangeProbe:
    """The probe of one batch from complex coil k-space the scored model did not read.

    Blobs sit on a fixed grid, moved by ``shift`` ``(rows, cols)`` pixels when training draws one,
    and are active where the local amplitude of the reference exceeds ``spec.foreground`` times
    the slice's largest; an empty slice has none.
    """
    if not torch.is_complex(reference_kspace) or reference_kspace.ndim != 4:
        raise ValueError(
            f"the change probe needs complex [B, C, H, W] k-space, got "
            f"{reference_kspace.dtype} {tuple(reference_kspace.shape)}."
        )
    y = reference_kspace
    bins = acquirable_bins(y).unsqueeze(1).to(y.real.dtype)
    reference = ifft2c(y * _lowpass(y, spec.blob_sigma_px / 2))
    if shift is None:
        shift = torch.zeros(2, device=y.device)
    shift = shift.to(y.real.dtype)
    rows, cols = (_axis(n, spec, s) for n, s in zip(y.shape[-2:], shift, strict=True))
    local = _pool(energy(reference), rows, cols)
    peak = local.amax(dim=(1, 2), keepdim=True)
    active = ((local > spec.foreground**2 * peak) & (peak > 0)).to(rows.dtype)
    return ChangeProbe(spec, reference, bins, rows, cols, active)
