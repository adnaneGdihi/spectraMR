"""What the scanner of an item did, as targets for a network that estimates it. All data is
SIMULATED."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from spectramr.data.plane.datasets._scanner_twin_carried import total_b0
from spectramr.data.plane.datasets._scanner_twin_coil_maps import positions
from spectramr.data.plane.datasets._scanner_twin_conditions import _nonlinearity
from spectramr.data.plane.datasets._scanner_twin_targets import pooled

__all__ = ["correction_truth", "error_truth", "nonlinear_shift"]


def nonlinear_shift(config: Any, row: Any, maps: Any, offset_mm: float) -> torch.Tensor:
    """``[2, h, w]`` x and y displacement (mm) of the object cells under the gradients of ``row``;
    0 without one."""
    if row is None:
        return maps.pd.new_zeros((2, *maps.pd.shape), dtype=torch.float32)
    where = positions(config, maps, offset_mm)
    moved = _nonlinearity(row).block(where.flatten(1))[:2] * 1e3
    return moved.reshape(2, *maps.pd.shape)


def correction_truth(config: Any, condition: Any, maps: Any) -> dict[str, torch.Tensor]:
    """Further targets of the deformations ``config.corrects`` names: ``error_b0_hz`` ``[1, n, n]``
    of the input scan and ``target_displacement_mm`` ``[2, n, n]``: under nonlinear gradients a
    spin at ``r`` of the target is encoded at ``r + d`` (x, y) in the input."""
    names = config.corrects or ()
    out = {}
    if "b0" in names:
        b0 = torch.as_tensor(total_b0(condition), device=maps.pd.device, dtype=torch.float32)
        out["error_b0_hz"] = pooled(maps, b0.expand_as(maps.pd))
    if "gradient_nonlinearity" in names:
        row = condition.errors and condition.errors.gradient_nonlinearity
        shift = nonlinear_shift(config, row, maps, condition.offset_mm)
        out["target_displacement_mm"] = F.avg_pool2d(shift, maps.oversample)
    return out


def error_truth(condition: Any, maps: Any) -> dict[str, torch.Tensor]:
    """``error_b0_hz`` and ``error_b1`` ``[1, n, n]``, the field offset and transmit scale of the
    scans; ``error_delay_us`` ``[3]`` and ``error_motion`` ``[2]`` (translation mm, rotation deg),
    the sizes of the input scan's errors. A movement's size is the standard deviation it is drawn
    with, not the path of this scan."""
    scanner, row = condition.scanner, condition.errors
    grid = maps.pd

    def image(value: Any) -> torch.Tensor:
        value = torch.as_tensor(value, device=grid.device)
        value = value.abs() if value.is_complex() else value
        return pooled(maps, value.to(torch.float32).expand_as(grid))

    motion = getattr(row, "motion", None)
    sizes = (0.0, 0.0) if motion is None else (motion.translation_mm, motion.rotation_deg)
    delay = (0.0, 0.0, 0.0) if row is None else row.gradient_delay_us
    return {
        "error_b0_hz": image(total_b0(condition)),
        "error_b1": image(scanner.b1_scale),
        "error_delay_us": torch.tensor(delay, dtype=torch.float32, device=grid.device),
        "error_motion": torch.tensor(sizes, dtype=torch.float32, device=grid.device),
    }
