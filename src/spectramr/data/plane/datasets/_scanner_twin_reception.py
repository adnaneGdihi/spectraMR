"""A simulated scan as a measured one arrives: the position of its echo, the lines it acquired, coil maps estimated from it, and a target that is itself a scan. All data is
SIMULATED."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_lines import COLUMNS, ROWS
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition
from spectramr.data.plane.datasets._scanner_twin_phase import with_map_phase
from spectramr.data.plane.datasets._scanner_twin_receiver import noise_factor, noise_level
from spectramr.data.plane.datasets._scanner_twin_targets import Acquisition, low_pass
from spectramr.data.rep_mask_patterns import seeded_generator
from spectramr.infrastructure.physics.coil_basis import whiten_coils
from spectramr.infrastructure.physics.coil_sensitivity import estimate_csm_espirit
from spectramr.infrastructure.physics.scan_coil_calibration import DEFAULT_CALIBRATION

__all__ = [
    "MAP_SOURCES",
    "acquired_support",
    "echo_shifted",
    "holds_maps",
    "one_set_of_maps",
    "received",
    "served_target",
]


def acquired_support(n: int, acquired: int | None) -> torch.Tensor:
    """``(n,)`` bool: the central ``acquired`` of ``n`` lines, all by default. Of 195 of 256 these are
    30 to 224, those of an M4Raw file."""
    count = n if acquired is None else acquired
    support = torch.zeros(n, dtype=torch.bool)
    support[(n - count) // 2 : (n - count) // 2 + count] = True
    return support


def holds_maps(config: Any, preset: str, anatomy: str) -> bool:
    """Whether coil maps on the object grid are needed: they are turned, shifted or mixed."""
    coils = config.scanners[preset].coils
    return (
        config.phase_encode_axis != ROWS
        or coils.noise_covariance is not None
        or coils.coil_coupling is not None
        or any(config.protocols[p].echo_shift for p in config.protocol_of[anatomy])
    )


def _echo_phase(maps: torch.Tensor, n: int, shift: float, dim: int) -> torch.Tensor:
    """``maps`` with the phase, linear along the readout, that puts the echo ``shift`` samples late."""
    cells = maps.shape[dim]
    pixel = (torch.arange(cells, device=maps.device) + 0.5) * (n / cells) - 0.5 - n // 2
    ramp = torch.exp(2j * math.pi * shift / n * pixel).to(maps.dtype)
    return maps * (ramp if dim == -1 else ramp[:, None])


def _line_support(config: Any, row: Any, device: torch.device) -> torch.Tensor:
    """The acquired lines of protocol ``row``, shaped to mask ``(..., ky, kx)``."""
    columns = config.phase_encode_axis == COLUMNS
    support = acquired_support(pair(config.matrix)[-1 if columns else -2], row.acquired_lines)
    return support.to(device) if columns else support.to(device)[:, None]


def echo_shifted(config: Any, row: Any, condition: Condition) -> Condition:
    """``condition`` for a scan of protocol ``row``, whose echo lies ``row.echo_shift`` samples late."""
    if not row.echo_shift:
        return condition
    readout = -2 if config.phase_encode_axis == COLUMNS else -1
    size = pair(config.matrix)[readout]
    maps = _echo_phase(condition.scanner.coil_maps, size, row.echo_shift, readout)
    target = condition.target and replace(condition.target, coil_maps=maps)
    return condition._replace(
        scanner=replace(condition.scanner, coil_maps=maps), target=target
    )


def _simulated_maps(scan: Acquisition, coils: Any) -> Acquisition:
    del coils
    return scan


def _espirit(scan: Acquisition, coils: Any) -> Acquisition:
    """The estimator of the M4Raw maps, on the calibration lines of the input scan."""
    maps = estimate_csm_espirit(
        scan.measured[None],
        len(scan.measured),
        kernel_size=int(DEFAULT_CALIBRATION["kernel_size"]),
        acs_size=coils.maps_acs_lines,
        eigen_threshold=float(DEFAULT_CALIBRATION["eigen_threshold"]),
    )
    if not isinstance(maps, torch.Tensor):
        raise TypeError(f"ESPIRiT gave {type(maps).__name__}, not maps")
    return scan._replace(coils=maps[0].to(scan.coils))


#: ``scanners.*.coils.maps`` to ``(scan, coils) -> scan``.
MAP_SOURCES = {"exact": _simulated_maps, "espirit": _espirit}


def one_set_of_maps(coils: Any, scans: list[Acquisition]) -> list[Acquisition]:
    """``scans`` of one session with the estimated maps of the first, as a measured session has one
    set for all its contrasts."""
    if coils.maps == "exact":
        return scans
    return [scan._replace(coils=scans[0].coils) for scan in scans]


def received(config: Any, row: Any, coils: Any, scan: Acquisition, noise: int) -> Acquisition:
    """``scan`` with only the lines that ``row`` acquires in its target, and with the coil maps its
    reconstruction would have. Its input has sampled no others."""
    if row.acquired_lines is not None:
        lines = _line_support(config, row, scan.reference.device)
        scan = scan._replace(reference=scan.reference * lines)
    return MAP_SOURCES[coils.maps](with_map_phase(scan, coils.map_phase, noise), coils)


def served_target(config: Any, row: Any, coils: Any, scan: Acquisition, noise: int) -> torch.Tensor:
    """The k-space of the target: noise-free, or with the noise of the mean of
    ``row.target_averages`` further scans on every line acquired."""
    if row.target_averages is None:
        return scan.reference
    gen = seeded_generator("scanner_twin_target", noise)
    white = torch.randn(scan.reference.shape, dtype=scan.reference.dtype, generator=gen)
    white = white.to(scan.reference.device)
    if (factor := noise_factor(coils)) is not None:
        # ``noise_std`` is the level over the coils that this noise has too.
        factor = torch.from_numpy(factor / noise_level(coils)).to(white)
        white = whiten_coils(white, factor)
    lines = _line_support(config, row, white.device)
    # The noise is per component, and that of the input: the mean of ``row.averages`` scans.
    size = scan.served_noise * math.sqrt(2 * row.averages / row.target_averages)
    return scan.reference + low_pass(white * lines, scan.matrix) * size
