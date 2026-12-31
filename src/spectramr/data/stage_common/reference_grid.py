"""When two images lie on one grid, how ``_ResampleToReferenceTransform`` picks its reference image
and what it does with another."""

from __future__ import annotations

from itertools import product

import numpy as np

#: Keys tried in order to find the reference image.
REFERENCE_PRIORITY = ("image", "input", "kspace")

#: Two grids are one when no corner voxel lies further apart than this part of a voxel,
#: which the rounding of a header never reaches.
SAME_GRID_VOXELS = 0.05

#: The least part of the reference that another scan must cover. Scans of one session cover 0.62 and
#: more; scans of one person on two scanners, which share no origin, cover 0.09 and less.
LEAST_COVER = 0.5

_SAMPLES = 16


def has_position(affine) -> bool:
    """Whether ``affine`` places a scan: arrays without a header carry the identity."""
    return not np.array_equal(np.asarray(affine), np.eye(4))


def _in_voxels(points, reference_affine, affine):
    """``points`` (N, 3), in voxels of the reference, as voxels of the grid of ``affine``."""
    world = np.asarray(reference_affine, dtype=np.float64) @ np.c_[points, np.ones(len(points))].T
    return np.linalg.solve(np.asarray(affine, dtype=np.float64), world)[:3].T


def same_grid(shape, reference_affine, affine) -> bool:
    """Whether two images of one ``shape`` have their voxels in the same places."""
    corners = np.array(list(product(*((0, n - 1) for n in shape))), dtype=np.float64)
    off = _in_voxels(corners, reference_affine, affine) - corners
    return bool(np.abs(off).max() <= SAME_GRID_VOXELS)


def cover(reference_shape, reference_affine, shape, affine) -> float:
    """The part of the reference volume, from 0 to 1, that lies inside the other volume."""
    axes = [np.linspace(0, n - 1, _SAMPLES) for n in reference_shape]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    at = _in_voxels(points, reference_affine, affine)
    return float(((at >= -0.5) & (at <= np.asarray(shape) - 0.5)).all(1).mean())


def grid_step(reference: str, name: str, grids: dict) -> str:
    """``keep`` or ``resample``: how ``name`` gets onto the grid of ``reference``.

    ``grids`` maps a name to its ``((X, Y, Z), affine)``. An image without a position of its own is
    matched by voxel.

    Raises:
        ValueError: the positions put less than :data:`LEAST_COVER` of the reference inside ``name``,
            or only one of two images of different shapes has a position.
    """
    (to, to_affine), (own, affine) = grids[reference], grids[name]
    to, own = tuple(to), tuple(own)
    placed = has_position(to_affine), has_position(affine)
    if not all(placed):
        if to == own:
            return "keep"
        if not any(placed):
            return "resample"
        without = name if placed[0] else reference
        raise ValueError(
            f"{name!r} {own} and {reference!r} {to} have different grids and {without!r} has no "
            "position in space, so they cannot be laid over each other. Give both files an affine, "
            "or store them on one grid."
        )
    if to == own and same_grid(to, to_affine, affine):
        return "keep"
    share = cover(to, to_affine, own, affine)
    if share < LEAST_COVER:
        raise ValueError(
            f"{name!r} covers {share:.0%} of {reference!r} by the positions in their files, so they "
            "come from different scanners or sessions and their voxels do not match. Declare "
            "register_to_reference under data.processing.transforms to align them."
        )
    return "resample"
