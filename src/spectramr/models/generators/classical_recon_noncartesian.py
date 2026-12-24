"""k-space off the grid for ``classical_recon``: what the route hands a method, and the solve.

A batch holds samples ``[B, C, M]``, a trajectory ``[B, 2, M]`` in radians per voxel, density weights
``[B, M]`` and coil maps ``[B, C, H, W]``, whose size is the image's. Which method reads what comes
from the solver's row; no method is named here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.data.index.noncartesian_index import ROUTE as SAMPLES_ROUTE

__all__ = [
    "SAMPLES_ROUTE",
    "TRAJECTORY",
    "TRAJECTORY_UNIT",
    "check_inputs",
    "density_weighted",
    "off_grid",
    "solve_samples",
    "undeliverable",
]

TRAJECTORY = "trajectory"
#: The unit the loader checks the trajectory in.
TRAJECTORY_UNIT = "rad/voxel"


def off_grid(meta: Mapping[str, Any]) -> bool:
    """The method reads samples on a trajectory, not a grid and its mask."""
    kind = meta["trajectory"]
    if kind not in ("cartesian", "non_cartesian"):
        raise ValueError(
            f"classical_recon: method {meta['name']!r} states the unknown trajectory {kind!r}."
        )
    return kind == "non_cartesian"


def undeliverable(meta: Mapping[str, Any]) -> str | None:
    """Why the samples route cannot serve this off-grid method, else ``None``."""
    name, arrays = meta["name"], meta["arrays"]
    required = {n for n, spec in arrays.items() if spec["required"]}
    if missing := sorted(required - {TRAJECTORY}):
        wanted = {n: arrays[n]["unit"] for n in missing}
        return f"method {name!r} requires {wanted} (array: unit), which {SAMPLES_ROUTE} does not serve."
    if (unit := arrays[TRAJECTORY]["unit"]) != TRAJECTORY_UNIT:
        return f"method {name!r} reads its trajectory in {unit!r}, and {SAMPLES_ROUTE} serves {TRAJECTORY_UNIT!r}."
    if axes := list(meta["coupled"]):
        return f"method {name!r} solves {axes} together, and {SAMPLES_ROUTE} serves single images."
    if meta["output_domain"] != "image":
        return (
            f"method {name!r} returns {meta['output_domain']!r}, and {SAMPLES_ROUTE} scores images."
        )
    return None


def density_weighted(meta: Mapping[str, Any], declared: bool) -> bool:
    """``density_weights``, refused on a method that takes no such weights."""
    if declared and not (off_grid(meta) and "weights" in meta["optional"]):
        raise ValueError(
            f"classical_recon: density_weights is for an off-grid method with optional weights; "
            f"{meta['name']!r} takes none. Remove it."
        )
    return bool(declared)


def check_inputs(weighted: bool) -> dict[str, Any]:
    """Shape-only stand-ins for ``solvers.check``: one coil, as many samples as 256 x 256 pixels."""
    count = 256 * 256
    axis = torch.linspace(-3.0, 3.0, count)
    inputs = {
        "kspace": torch.ones((1, 1, count), dtype=torch.complex64),
        "maps": torch.ones((1, 1, 256, 256), dtype=torch.complex64),
        "arrays": {TRAJECTORY: torch.stack([axis, axis])},
    }
    if weighted:
        inputs["weights"] = torch.ones(1, count)
    return inputs


def solve_samples(
    model: Any,
    samples: torch.Tensor,
    maps: torch.Tensor | None,
    trajectory: torch.Tensor | None,
    density: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """The outputs of ``model``'s method for the batch; raises naming what the batch lacks."""
    wanted = {"sensitivity_maps": maps, "k_trajectory": trajectory}
    if model.density_weights:
        wanted["dcf"] = density
    if missing := [name for name, value in wanted.items() if value is None]:
        raise ValueError(
            f"classical_recon: {model.method!r} reads samples off the grid and was handed no "
            f"{missing}; data.dataset_type: {SAMPLES_ROUTE} serves them."
        )
    if samples.ndim != 3 or not samples.is_complex():
        raise ValueError(
            f"classical_recon: samples off the grid are complex [B, C, M], got {samples.dtype} "
            f"{tuple(samples.shape)}."
        )
    result = model.reconstruct(
        samples.to(torch.complex64),
        maps=maps,
        arrays={TRAJECTORY: trajectory},
        weights=density if model.density_weights else None,
    )
    return result.outputs
