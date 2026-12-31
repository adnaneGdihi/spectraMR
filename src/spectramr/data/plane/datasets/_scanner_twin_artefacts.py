"""Degradations the sequence engine does not simulate, on the input k-space of a scan. All data is
SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.plane.datasets._scanner_twin_targets import band
from spectramr.infrastructure.physics.degradations.registry import apply_degradation
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

__all__ = ["add_artefacts"]


def add_artefacts(scan: Any, artefacts: Any, lines: list[int], seed: int) -> Any:
    """``scan`` with each of ``artefacts`` (name to severity) on the acquired ``lines`` of its
    measured k-space. The reference stays as it is."""
    if not artefacts:
        return scan
    # The lines of a volume are its (kz, ky) positions, kz outer.
    lined = scan.measured.flatten(1, -2)
    n, m, device = lined.shape[-1], scan.matrix, lined.device
    first = band(n, m).start
    rows = torch.tensor(lines, device=device)[:, None] + first
    cols = torch.arange(m, device=device) + first
    # One block of sampled lines, so that a severity relative to the k-space keeps its meaning.
    # The registry takes an image and adds these in its k-space, so the block goes in as one.
    block = ifft2c(lined[None, :, rows, cols])
    for index, name in enumerate(sorted(artefacts)):
        block = apply_degradation(name, block, artefacts[name], seed=seed + index)
    measured = lined.clone()
    measured[:, rows, cols] = fft2c(block)[0]
    return scan._replace(measured=measured.view(scan.measured.shape))
