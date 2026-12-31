"""The phase of the served coil maps, and with it the phase of the image they combine to. All data is
SIMULATED.

An exact receive map holds the whole phase of its coil, so a spin echo combines to a real image. Maps
estimated from a scan (ESPIRiT) hold phases relative to one coil: the image keeps the phase of that
coil and the constant phase of the receiver, which differs from scan to scan.
"""

from __future__ import annotations

import math

import torch

from spectramr.data.plane.datasets._scanner_twin_targets import Acquisition
from spectramr.data.rep_mask_patterns import seeded_generator

__all__ = ["MAP_PHASES", "with_map_phase"]


def _exact(scan: Acquisition, seed: int) -> Acquisition:
    del seed
    return scan


def _first_coil(scan: Acquisition, seed: int) -> Acquisition:
    """The first coil's map real and positive, and the k-space turned by the receiver's phase."""
    phase = torch.sgn(scan.coils[:1])
    phase = torch.where(phase == 0, 1.0, phase)
    turn = 2 * math.pi * torch.rand(1, generator=seeded_generator("scanner_twin_phase", seed))
    receiver = complex(torch.polar(torch.ones(1), turn))
    return scan._replace(
        coils=scan.coils * phase.conj(),
        measured=scan.measured * receiver,
        reference=scan.reference * receiver,
    )


#: ``scanners.*.coils.map_phase`` to ``(scan, noise seed) -> scan``.
MAP_PHASES = {"exact": _exact, "first_coil": _first_coil}


def with_map_phase(scan: Acquisition, name: str, seed: int) -> Acquisition:
    """``scan`` with coil maps on the phase convention ``name``; ``seed`` is that of its noise."""
    return MAP_PHASES[name](scan, seed)
