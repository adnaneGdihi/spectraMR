"""The lines of a simulated scan: which are sampled, and the axis they step along. All data is
SIMULATED.

The sequences and the closed form read along x and encode y. For lines that are columns, x is encoded.
Exchanging the names of x and y changes no physics if everything with a place or a direction is
renamed with them: the patient, the coils, the field maps and the errors of each gradient axis. So the
scan runs in renamed coordinates and its result is named back. Patient, coils and magnet keep their
places; only the gradients exchange roles.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields, replace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_lines import COLUMNS
from spectramr.data.normalization.kspace_scale import acs_band_rows
from spectramr.data.plane.datasets._scanner_twin_conditions import Condition
from spectramr.data.plane.datasets._scanner_twin_targets import Acquisition
from spectramr.data.rep_mask_lines import draw_rep_masks
from spectramr.data.rep_mask_patterns import draw_rep_masks_2d
from spectramr.infrastructure.physics.sampling.mask_generator.native_lines import line_mask
from spectramr.infrastructure.physics.sampling.mask_type import MaskType

__all__ = ["exchanged_maps", "exchanged_scanner", "sampled_lines", "slab_lines", "with_lines_along"]

_AXIS = {"x": "y", "y": "x", "z": "z"}


def _random_lines(scanner: Any, support: torch.Tensor, key: int) -> torch.Tensor:
    mask, _ = draw_rep_masks(
        support, acceleration=scanner.acceleration,
        center_fraction=scanner.center_fraction, mode="same", keys=("scanner_twin", key),
    )  # fmt: skip
    return mask


def _equispaced_lines(scanner: Any, support: torch.Tensor, key: int) -> torch.Tensor:
    """Every ``acceleration``-th line from line 0 and the calibration band; nothing is drawn."""
    del key
    n = len(support)
    lattice = line_mask(
        MaskType.EQUISPACED, (n, 1), scanner.acceleration, None, center_fraction=0.0
    )
    mask = lattice[:, 0].bool()
    mask[acs_band_rows(n, scanner.center_fraction, min_lines=0)] = True
    return mask & support


#: ``scanners.*.line_pattern`` to ``(preset, acquired lines, key of the draw) -> (n,)`` bool.
LINE_PATTERNS = {"random": _random_lines, "equispaced": _equispaced_lines}


def sampled_lines(scanner: Any, support: torch.Tensor, key: int) -> list[int]:
    """The lines of ``support``, ``(n,)`` bool, that the preset ``scanner`` samples."""
    return LINE_PATTERNS[scanner.line_pattern](scanner, support, key).nonzero().flatten().tolist()


def slab_lines(scanner: Any, n: int, partitions: int, key: int) -> list[int]:
    """The ``kz * n + ky`` of a slab that the preset ``scanner`` samples: a Poisson disk."""
    mask = draw_rep_masks_2d(
        "poisson_disk",
        torch.ones(n, dtype=torch.bool),
        partitions,
        acceleration=scanner.acceleration,
        center_fraction=scanner.center_fraction,
        mode="same",
        keys=("scanner_twin", key),
    )[0]
    return mask.flatten().nonzero().flatten().tolist()


def _exchanged(value: Any) -> Any:
    """A map with its last two axes, y and x, exchanged; a number as it is."""
    return value.mT.contiguous() if isinstance(value, torch.Tensor) else value


def exchanged_maps(maps: Any) -> Any:
    """The library's ``TissueMaps`` or ``Slab`` in the other coordinates."""
    if getattr(maps, "flow", None) is not None:
        raise ValueError("scanner_twin.phase_encode_axis: -1 does not turn the flow of blood")
    new = {f.name: _exchanged(getattr(maps, f.name)) for f in fields(maps)}
    new["fov_mm"] = tuple(reversed(maps.fov_mm))
    if layers := getattr(maps, "layers", ()):
        new["layers"] = tuple(exchanged_maps(layer) for layer in layers)
    return replace(maps, **new)


def exchanged_scanner(scanner: Any) -> Any:
    """The library's ``ScannerCondition`` in the other coordinates."""
    if scanner.coil_seed is not None:
        raise ValueError("coils drawn by the scan would not keep their places: pass coil_maps")
    spread = scanner.b0_spread_hz  # along x, y and z
    return replace(
        scanner,
        b0_hz=_exchanged(scanner.b0_hz),
        b1_scale=_exchanged(scanner.b1_scale),
        coil_maps=_exchanged(scanner.coil_maps),
        b0_axis=_AXIS[scanner.b0_axis],
        b0_spread_hz=None if spread is None else _exchanged(spread[[1, 0, 2]]),
        errors=None if scanner.errors is None else _exchanged_errors(scanner.errors),
    )


def _exchanged_input(scanner: Any) -> Any:
    """What an input scan adds to a scanner that is already in the other coordinates; twice, it is the same."""
    if scanner.errors is not None:
        scanner = replace(scanner, errors=_exchanged_errors(scanner.errors))
    if scanner.echo is None:
        return scanner
    x, y, z = scanner.echo.shift
    return replace(scanner, echo=replace(scanner.echo, shift=(y, x, z)))


def _exchanged_errors(errors: Any) -> Any:
    """Delays and displacements change places. Seen in a mirror, a turn about z changes its sense."""
    if errors.gradient_nonlinearity is not None:
        raise ValueError("scanner_twin.phase_encode_axis: -1 does not turn gradient_nonlinearity")
    x, y, z = errors.gradient_delay_us
    motion = errors.motion
    if motion is not None:
        turn = motion.rotation_deg
        if turn[:, :2].any():
            raise ValueError("scanner_twin.phase_encode_axis: -1 takes rotations about z only")
        motion = replace(
            motion, translation_mm=motion.translation_mm[:, [1, 0, 2]], rotation_deg=-turn
        )
    errors = replace(errors, gradient_delay_us=(y, x, z), motion=motion)
    if not any(scale := errors.gradient_scale_error):
        return errors
    return replace(errors, gradient_scale_error=(scale[1], scale[0], scale[2]))


def _exchanged_scan(scan: Acquisition) -> Acquisition:
    names = ("measured", "reference", "mask", "coils", "shading")
    applied = tuple(_exchanged_input(row) for row in scan.applied)
    return scan._replace(applied=applied, **{name: _exchanged(getattr(scan, name)) for name in names})


def with_lines_along(
    axis: int, maps: Any, condition: Condition
) -> tuple[Any, Condition, Callable[[Acquisition], Acquisition]]:
    """``(maps, condition, back)``: what to scan for lines along ``axis`` of the k-space, and what
    names the result back. The same objects for rows, the axis of the sequences."""
    if axis != COLUMNS:
        return maps, condition, lambda scan: scan
    condition = condition._replace(
        scanner=exchanged_scanner(condition.scanner),
        target=condition.target and exchanged_scanner(condition.target),
        exchange=_exchanged_input,
    )
    return exchanged_maps(maps), condition, _exchanged_scan
