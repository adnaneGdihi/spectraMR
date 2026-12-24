"""k-t undersampling masks for dynamic, velocity-encoded Cartesian acquisitions.

A phase-contrast cine samples a phase-encode grid (``ky`` for a 2D acquisition,
``(ky, kz)`` for 3D; readout is always fully encoded) once per velocity encoding
and cardiac frame. Drawing a different pattern per ``(encoding, frame)`` makes the
aliasing incoherent along time, which is what k-t reconstructions exploit.

These masks are indexed by ``(E, T)`` before the grid, a shape the 2D
``KSpaceAccelerator`` family (a timestep-progressive degradation schedule with a
fixed seed) cannot express, so they live here with their own name table, kept
disjoint from :class:`~spectramr.infrastructure.physics.sampling_registry.SamplingPatternRegistry`.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from spectramr.core.native_extension import extension_submodule

masks = extension_submodule("the k-t masks", "masks", ("kt_batch",))


def kt_variable_density_mask(
    shape: tuple[int, ...],
    acceleration: float,
    *,
    seed: int,
    grid_ndim: int = 2,
    center_fraction: float = 0.08,
    sigma: float = 0.3,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Gaussian variable-density k-t mask with a fully sampled centre.

    Every grid frame (one per leading index, e.g. ``(E, T)``) gets exactly
    ``round(N / acceleration)`` samples, ``N`` the grid size: the centre box, then
    points drawn without replacement with probability proportional to a Gaussian
    in normalised coordinates (Gumbel top-k), independently per frame, by
    ``spectramr_io.masks.kt_batch`` on ``device``.

    Args:
        shape: ``(*leading, *grid)``; the last ``grid_ndim`` axes are the phase-encode grid.
        acceleration: ``R >= 1``, the same in every frame.
        seed: stream seed; frame ``f`` draws uniforms ``f * N ...`` of it, so a mask is
            reproducible from ``(seed, shape)`` on a CPU or a CUDA ``device`` alike.
        grid_ndim: 1 (``ky``) or 2 (``ky, kz``).
        center_fraction: centre box width per grid axis, as a fraction of that axis.
        sigma: Gaussian width in normalised ``[-1, 1]`` coordinates.
        device: where the mask is drawn and returned; the run's accelerator for device-side masks.

    Returns:
        Bool tensor of ``shape``.
    """
    if grid_ndim not in (1, 2) or len(shape) < grid_ndim:
        raise ValueError(f"grid_ndim must be 1 or 2 and fit in shape {shape}; got {grid_ndim}")
    grid = tuple(int(n) for n in shape[len(shape) - grid_ndim :])
    frames = math.prod(shape[: len(shape) - grid_ndim])
    mask = masks.kt_batch(
        grid, acceleration, center_fraction, sigma, frames, int(seed), device=device, dtype=torch.bool
    )
    return mask.reshape(shape)


#: Pattern name -> sampler. Names must not collide with the 2D registry's.
KT_SAMPLING_PATTERNS: dict[str, Callable[..., torch.Tensor]] = {
    "kt_vd_gaussian": kt_variable_density_mask,
}


def kt_sampling_pattern(name: str) -> Callable[..., torch.Tensor]:
    """Resolve a k-t pattern name; raises on an unknown one."""
    try:
        return KT_SAMPLING_PATTERNS[name]
    except KeyError:
        raise ValueError(
            f"unknown k-t sampling pattern {name!r}; known: {sorted(KT_SAMPLING_PATTERNS)}"
        ) from None


__all__ = ["KT_SAMPLING_PATTERNS", "kt_sampling_pattern", "kt_variable_density_mask"]
