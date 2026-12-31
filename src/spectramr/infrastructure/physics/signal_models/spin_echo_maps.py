r"""Spin-echo signal of tissue maps and its classical voxelwise inversion.

.. math:: S = \mathrm{PD}\,(1 - e^{-TR/T_1})\,e^{-TE/T_2}\,e^{-b\,\mathrm{ADC}}

The fit is the baseline a mapping network must beat: it sees the same images, uses the exact signal
equation and knows nothing about neighbouring voxels.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import torch

__all__ = [
    "ADC_RANGE",
    "diffusion_adc",
    "diffusion_adc_present",
    "fit_spin_echo_maps",
    "spin_echo_fit_defined",
    "spin_echo_log_jacobian",
    "spin_echo_signal",
]

#: ``(TR ms, TE ms, b s/mm^2)`` of one contrast.
Protocol = tuple[float, float, float]
#: The ADC (mm^2/s) an estimate is kept in; free water at 37 degrees has 3e-3.
ADC_RANGE = (0.0, 4e-3)
#: Smallest difference of two b-values an ADC is fitted to, s/mm^2.
MIN_B_SPREAD = 100.0


def spin_echo_signal(
    t1_ms: torch.Tensor,
    t2_ms: torch.Tensor,
    pd: torch.Tensor,
    adc: torch.Tensor,
    protocols: Sequence[Protocol],
) -> torch.Tensor:
    """``[B, N_c, H, W]`` magnitudes of ``[B, 1, H, W]`` maps (ADC in mm^2/s)."""
    return torch.cat(
        [
            pd * -torch.expm1(-tr / t1_ms) * torch.exp(-te / t2_ms - b * adc)
            for tr, te, b in protocols
        ],
        dim=1,
    )


def _diffusion_pair(protocols: Sequence[Protocol]) -> list[int]:
    """The contrasts that share TR and TE and differ in b."""
    for tr, te, _ in protocols:
        same = [i for i, p in enumerate(protocols) if p[:2] == (tr, te)]
        if max(protocols[i][2] for i in same) - min(protocols[i][2] for i in same) > MIN_B_SPREAD:
            return same
    raise ValueError(f"an ADC needs two contrasts of equal TR and TE and different b: {protocols}")


def spin_echo_fit_defined(protocols: Sequence[Protocol]) -> bool:
    """Whether :func:`fit_spin_echo_maps` has the three (TR, TE) pairs and the diffusion pair it
    needs."""
    try:
        _diffusion_pair(protocols)
    except ValueError:
        return False
    return len({p[:2] for p in protocols}) >= 3


def diffusion_adc(images: torch.Tensor, protocols: Sequence[Protocol]) -> torch.Tensor:
    """``[B, 1, H, W]`` ADC by the log-linear fit of the diffusion pair of ``[B, N_c, H, W]``.

    The b-values are Python numbers, so a training step does not wait for the device as
    ``fit_adc_loglinear``, which checks a tensor of them, would.
    """
    pair = _diffusion_pair(protocols)
    b = [protocols[i][2] for i in pair]
    mean = sum(b) / len(b)
    spread = sum((v - mean) ** 2 for v in b)
    slope = [(mean - v) / spread for v in b]
    logs = images[:, pair].clamp_min(1e-6).log()
    total = sum(w * logs[:, i : i + 1] for i, w in enumerate(slope))
    return cast(torch.Tensor, total).clamp(*ADC_RANGE)


def diffusion_adc_present(
    images: torch.Tensor, protocols: Sequence[Protocol], present: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`diffusion_adc` over the contrasts ``present`` ``[B, N_c]`` marks, per sample, and
    ``[B, 1, 1, 1]`` 1 where those hold two b-values; elsewhere the ADC means nothing."""
    pair = _diffusion_pair(protocols)
    b = images.new_tensor([protocols[i][2] for i in pair])
    keep = present[:, pair].to(images.dtype)
    mean = (keep * b).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1.0)
    spread = (keep * (b - mean).square()).sum(1, keepdim=True)
    valid = (spread > MIN_B_SPREAD**2 / 2).to(images.dtype)
    slope = keep * (mean - b) / spread.clamp_min(1.0)
    logs = images[:, pair].clamp_min(1e-6).log()
    adc = (slope[:, :, None, None] * logs).sum(1, keepdim=True).clamp(*ADC_RANGE)
    return adc, valid[:, :, None, None]


def spin_echo_log_jacobian(maps: torch.Tensor, protocols: Sequence[Protocol]) -> torch.Tensor:
    """``[B, N_c, 4, H, W]``: derivative of each protocol's signal with respect to the log of
    T1, T2, PD and ADC, ``maps`` ``[B, 4, H, W]`` in that order (ms, ms, any, mm^2/s)."""
    t1, t2, pd, adc = maps.unsqueeze(1).unbind(2)
    tr, te, b = (maps.new_tensor(v)[None, :, None, None] for v in zip(*protocols, strict=True))
    t1, t2 = t1.clamp_min(1.0), t2.clamp_min(1.0)
    decay = (-tr / t1).exp()
    recovery = (1.0 - decay).clamp_min(1e-6)
    signal = pd * recovery * (-te / t2 - b * adc).exp()
    return torch.stack(
        [-signal * (tr / t1) * decay / recovery, signal * te / t2, signal, -signal * b * adc], dim=2
    )


def fit_spin_echo_maps(
    images: torch.Tensor,
    protocols: Sequence[Protocol],
    *,
    grid: int = 100,
    present: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """``t1_ms``, ``t2_ms``, ``pd``, ``adc`` of ``[B, N_c, H, W]`` magnitudes, each ``[B, 1, H, W]``.

    ADC by the log-linear fit of the diffusion pair; then T1 and T2 by matching a ``grid x grid``
    logarithmic dictionary (200 to 5000 ms, 10 to 2500 ms) and PD by least squares. ``present``
    ``[B, N_c]`` 0 leaves a contrast out of its item's fit; an item without a b pair has ADC 0, and one
    with fewer than three (TR, TE) pairs has maps the data do not determine.
    """
    if images.dim() != 4 or images.shape[1] != len(protocols):
        raise ValueError(f"{tuple(images.shape)} images do not match {len(protocols)} protocols")
    if len({p[:2] for p in protocols}) < 3:
        raise ValueError(f"T1, T2 and PD need three different (TR, TE) pairs: {protocols}")
    b = images.new_tensor([p[2] for p in protocols])
    if present is None:
        adc = diffusion_adc(images, protocols)
    else:
        adc, valid = diffusion_adc_present(images, protocols, present)
        adc = adc * valid
        images = images * present[:, :, None, None]
    undone = images * torch.exp(b.view(1, -1, 1, 1) * adc)
    axes = (
        torch.logspace(math.log10(lo), math.log10(hi), grid, device=images.device)
        for lo, hi in ((200.0, 5000.0), (10.0, 2500.0))
    )
    t1, t2 = (a.reshape(1, 1, -1, 1) for a in torch.meshgrid(*axes, indexing="ij"))
    static = [(tr, te, 0.0) for tr, te, _ in protocols]
    one, zero = torch.ones_like(t1), torch.zeros_like(t1)
    atoms = spin_echo_signal(t1, t2, one, zero, static)[0, :, :, 0].to(images.dtype)
    voxels = undone.movedim(1, -1)
    if present is None:
        norm = atoms.norm(dim=0)
        best = (voxels @ (atoms / norm)).argmax(-1)
        pd = (atoms.T[best] * voxels).sum(-1) / norm[best].square()
    else:
        keep = present.to(atoms.dtype)
        norm = (keep @ atoms.square()).sqrt().clamp_min(1e-12)
        match = torch.einsum("bhwn,na->bhwa", voxels, atoms) / norm[:, None, None]
        best = match.argmax(-1)
        chosen = atoms.T[best] * keep[:, None, None]
        pd = (chosen * voxels).sum(-1) / chosen.square().sum(-1).clamp_min(1e-12)
    return {
        "t1_ms": t1.flatten()[best][:, None].to(images.dtype),
        "t2_ms": t2.flatten()[best][:, None].to(images.dtype),
        "pd": pd[:, None],
        "adc": adc,
    }
