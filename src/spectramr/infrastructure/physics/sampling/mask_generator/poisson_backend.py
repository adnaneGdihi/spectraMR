"""Variable-density Poisson-disc saturation, drawn by ``spectramr_io.masks`` (Philox4x32-10).

The one draw: a saturated set, the bisected radius and the mask trimmed to a count all run in the
extension, on a CPU or CUDA tensor. Seeds come from one draw of the caller's generator, so masks
are not reproducible against any pre-native (torch RNG) Poisson mask.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import ModuleType
from typing import Any

import torch

from spectramr.core import native_extension
from spectramr.core.env_names import SPECTRAMR_POISSON_MASK_BACKEND

from ..constants import POISSON_DENSITY_SLOPE

ENV_VAR = SPECTRAMR_POISSON_MASK_BACKEND
_USER = "the Poisson-disc masks"


def reject_retired_selector(environ: Mapping[str, str] | None = None) -> None:
    """Raise when ``SPECTRAMR_POISSON_MASK_BACKEND`` is set to anything, empty included."""
    value = (os.environ if environ is None else environ).get(ENV_VAR)
    if value is not None:
        raise ValueError(
            f"{ENV_VAR}={value!r} is set, but the python Poisson backend is retired: the native "
            f"Philox draw is the only one. Unset {ENV_VAR}."
        )


reject_retired_selector()


def native() -> ModuleType:
    return native_extension.extension_for(_USER)


def _masks() -> ModuleType:
    # The Poisson kernels live in spectramr_io.masks, not on the package top level.
    return native().masks


def _seed(generator: torch.Generator) -> int:
    return int(torch.randint(0, 2**63 - 1, (1,), dtype=torch.int64, generator=generator))


def variable_density_poisson_disc(
    allowed: torch.Tensor,
    radius: float,
    generator: torch.Generator,
    *,
    density_slope: float = POISSON_DENSITY_SLOPE,
) -> torch.Tensor:
    """A saturated variable-density Poisson-disc set on the bins ``allowed`` marks, seeded by one draw."""
    grid = allowed.bool().contiguous().numpy()
    kept = _masks().poisson_disc(grid, float(radius), 1, _seed(generator), 0, density_slope)
    return torch.from_numpy(kept[0])


def poisson_radius(
    allowed: torch.Tensor, need: int, *, density_slope: float = POISSON_DENSITY_SLOPE
) -> float:
    """Largest radius whose saturated set holds ``need`` bins, bisected in Rust on a fixed stream."""
    return float(_masks().bisect_radius(allowed.bool(), int(need), density_slope))


def poisson_mask(
    support: torch.Tensor,
    calib: torch.Tensor,
    count: int,
    radius: float,
    generator: torch.Generator,
    *,
    density_slope: float = POISSON_DENSITY_SLOPE,
) -> torch.Tensor:
    """``calib`` plus a saturated set trimmed or topped up to ``count`` bins, all in Rust.

    A CUDA tensor draws on the device (``poisson_batch``).
    """
    out, _, _ = _masks().poisson_batch(
        support.bool(), calib.bool(), int(count), float(radius), 1, _seed(generator), 0, density_slope
    )
    return out[0]


def poisson_backend_provenance() -> dict[str, Any]:
    return {
        "rng": "philox4x32-10",
        "radius_and_trim": "native",
        "extension_version": native_extension.extension_version(),
    }
