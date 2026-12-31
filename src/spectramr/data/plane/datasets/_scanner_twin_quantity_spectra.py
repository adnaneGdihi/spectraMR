"""The ``quantity`` item of ``scan.kind: spectra``: spectra as the channels of an image, or of the one
pixel of a voxel, and the amounts they hold. All data is SIMULATED."""

from __future__ import annotations

import json
from typing import Any

import torch

from spectramr.core.quantity_scan import Shot
from spectramr.core.quantity_spectra import take_spectra
from spectramr.data.plane.datasets._scanner_twin_kinds import HEADROOM

__all__ = ["spectra_keys"]


def spectra_keys(shot: Shot, common: dict[str, Any]) -> dict[str, Any]:
    """``input`` ``[2 K N, H, W]``: of each of the ``N`` scans the real parts of ``K`` points, then the
    imaginary ones. ``target`` ``[M, H, W]`` in mM. ``H = W = 1`` for a voxel, whose place is ``voxel_mask``."""
    taken = take_spectra(shot)
    parts = torch.stack([taken.spectra.real, taken.spectra.imag], 1)
    scale = HEADROOM * taken.spectra.abs().amax()
    served = dict(common)
    if (box := taken.box) is not None:
        served = {k: _within(v, box) if v.ndim else v for k, v in common.items()}
        served["voxel_mask"] = box.float()[None]
    return served | {
        "input": (parts / scale).flatten(0, 2).float(),
        "target": taken.truth.float(),
        "input_estimate": taken.estimate.float(),
        "spectrum_ppm": taken.ppm.to(parts.device, torch.float32),
        "spectrum_noise_std": scale.new_tensor(taken.noise_std) / scale,
        "scale": scale,
        "metadata": {"quantity": json.dumps(taken.facts, sort_keys=True)},
    }


def _within(value: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    """The mean ``[1, 1, 1]`` of an image over the voxel."""
    weight = torch.nn.functional.adaptive_avg_pool2d(box.float()[None], value.shape[-2:])
    return ((value * weight).sum() / weight.sum()).reshape(1, 1, 1)
