"""A two-tissue object on a small scanner with uneven fields, for the tests of the differentiable scan."""

from __future__ import annotations

from typing import Any

import torch
from spectramr_io import scanner_twin
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_library import write_sequence
from spectramr_io.tissue_maps import TissueMaps

from spectramr.infrastructure.physics.differentiable_scan import Slice

N, FOV = 16, 160.0
FIELD_T = 3.0
_OPTIONS: dict[str, dict[str, Any]] = {
    "spin_echo": {"tr_ms": 500.0, "te_ms": 30.0, "dummies": 8},
    "gradient_echo": {"tr_ms": 600.0, "te_ms": 8.0, "flip_deg": 40.0, "dummies": 20},
    "fast_spin_echo": {
        "tr_ms": 2500.0, "te_ms": 24.0, "echo_train": 4, "echo_spacing_ms": 12.0, "ti_ms": 300.0,
        "refocus_deg": 150.0,
    },
}  # fmt: skip


def sequence(family: str, **more: Any) -> Any:
    text = write_sequence(
        family, matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=5.0, dwell_us=20.0,
        **_OPTIONS[family], **more,
    )  # fmt: skip
    return read_pulseq(text.encode(), ideal_spoiling=True)


def small_slice(oversample: int = 2) -> Slice:
    m = N * oversample
    g = (torch.arange(m) + 0.5) / m * 2.0 - 1.0
    y, x = torch.meshgrid(g, g, indexing="ij")
    blob = (x - 0.2).square() + (y + 0.1).square() < 0.05
    inside = (x / 0.6).square() + (y / 0.7).square() < 1.0
    coils = [
        torch.exp(-((x - a).square() + (y - b).square()) / 1.5)
        * torch.polar(torch.ones_like(x), a * x + b * y)
        for a, b in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0))
    ]
    return Slice(
        t1_ms=torch.where(blob, 2000.0, 900.0), t2_ms=torch.where(blob, 150.0, 70.0),
        pd=inside * torch.where(blob, 1.0, 0.8), b0_hz=20.0 * x + 15.0 * x * y,
        b1=1.0 + 0.1 * x - 0.05 * y.square(), coils=torch.stack(coils), fov_mm=(FOV, FOV),
        field_t=FIELD_T,
    )  # fmt: skip


def played(one: Slice, seq: Any, lines: int, errors: Any = None) -> torch.Tensor:
    """``[C, L, N]`` of the last ``lines`` readouts, from the simulator's sequence engine."""
    zero = torch.zeros_like(one.pd)
    ppm = zero if one.shift_hz is None else one.shift_hz / (GAMMA_MHZ_T * FIELD_T)
    maps = TissueMaps(
        one.t1_ms, one.t2_ms, one.pd, zero, ppm, torch.ones_like(one.pd, dtype=torch.uint8), zero,
        False, FIELD_T, one.fov_mm, 5.0, ("none", "tissue"),
    )  # fmt: skip
    scanner = scanner_twin.ScannerCondition(
        FIELD_T, len(one.coils), coil_seed=None, b0_hz=one.b0_hz, b1_scale=one.b1,
        coil_maps=one.coils, errors=errors,
    )  # fmt: skip
    out = scanner_twin.play(seq, maps, scanner, matrix=(N, N), noise_seed=None, min_amplitude=1e-3)
    return out.signal.unflatten(1, (len(out.samples), -1))[:, -lines:]


def distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())
