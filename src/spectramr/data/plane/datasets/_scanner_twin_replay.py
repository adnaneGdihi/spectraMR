"""The full simulator on predicted tissue maps: the k-space the item's protocols would give them,
to hold against the measured one. All data is SIMULATED; validation only."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_grid import is_rectangular
from spectramr.data.plane.datasets._scanner_twin_library import part, twin_library
from spectramr.data.plane.datasets._scanner_twin_sequences import write_spin_echo
from spectramr.data.plane.datasets._scanner_twin_targets import on_grid

__all__ = ["replay_anatomy", "simulate_replay"]


def replay_anatomy(config: Any, contrasts: list[int]) -> str:
    """The one anatomy of ``data.scanner_twin``, if every picked protocol can be replayed."""
    if config is not None and is_rectangular(config):
        raise ValueError("replay.verify: simulator replays a square grid")
    if config is None or config.item != "session" or len(config.protocol_of) != 1:
        raise ValueError(
            "replay.verify: simulator needs data.scanner_twin with item session and one anatomy"
        )
    ((anatomy, names),) = config.protocol_of.items()
    for index in contrasts:
        row = config.protocols[names[index]]
        if (
            not row.closed_form
            or row.asl
            or row.contrast_minutes
            or row.draw is not None
            or (row.matrix or config.matrix) != config.matrix
        ):
            raise ValueError(
                f"replay.verify: simulator replays a closed-form spin echo at the run's matrix; "
                f"protocol {names[index]!r} is not one. List it out with replay.contrasts."
            )
    return anatomy


def simulate_replay(
    config: Any,
    maps: dict[str, torch.Tensor],
    coils: torch.Tensor,
    mask: torch.Tensor,
    acquisition: torch.Tensor,
    contrasts: list[int],
) -> torch.Tensor:
    """``[M, C, n, n]`` noise-free k-space of one item: ``maps`` ``[1, n, n]`` each, ``coils``
    ``[C, n, n]``, ``mask`` ``[N, n, n]``, ``acquisition`` ``[N, 12]``. Errors of the scanner
    (field offset, delays, movement) are not replayed."""
    twin = twin_library()[1]
    tissue = part("replay.verify", "tissue_maps", ("TissueMaps",))
    anatomy = replay_anatomy(config, contrasts)
    n = mask.shape[-1]
    fov = config.fov_mm[anatomy]
    slice_mm, field_t = float(acquisition[0, 7]), float(acquisition[0, 8])
    zero = torch.zeros_like(maps["pd"][0])
    predicted = tissue.TissueMaps(
        maps["t1_ms"][0].clamp_min(1.0),
        maps["t2_ms"][0].clamp_min(1.0),
        maps["pd"][0],
        maps["adc"][0] if "adc" in maps else zero,
        zero,
        zero.to(torch.uint8),
        zero,
        "adc" in maps,
        field_t,
        (fov, fov),
        slice_mm,
        ("predicted",),
        oversample=1,
    )
    scanner = twin.ScannerCondition(field_t, coils.shape[0], coil_seed=None, coil_maps=coils)
    out = []
    for index in contrasts:
        name = config.protocol_of[anatomy][index]
        lines = mask[index, :, n // 2].nonzero().flatten().tolist()
        _, seq = write_spin_echo(config, anatomy, name, slice_mm, lines, n)
        scan = twin.scan(seq, predicted, scanner, noise_seed=None)
        out.append(on_grid(scan.kspace, scan.line_index, n))
    return torch.stack(out)
