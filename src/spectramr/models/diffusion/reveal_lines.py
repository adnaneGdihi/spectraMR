"""Line-axis resolution of Cartesian line masks, for the reveal-band attribution."""

from __future__ import annotations

import torch
from torch import Tensor

#: Spatial dim each line axis indexes, on a ``[..., H, W]`` k-space tensor.
#: ``"y"`` names full rows (constant k_y, the phase-encode line an MR sequence
#: actually acquires); ``"x"`` names full columns.
_LINE_AXIS_DIM: dict[str, int] = {"y": -2, "x": -1}


def _squeeze_to_plane(mask: Tensor) -> Tensor:
    """Reduce a mask of any leading shape to one boolean ``[H, W]`` plane.

    Sampling masks arrive as ``[B, 1, H, W]``, ``[1, H, W]`` or ``[H, W]``, and
    the channel axis on a real-stacked arm repeats the same pattern per Re/Im
    channel. Reducing with ``any`` rather than indexing ``[0, 0]`` keeps the
    answer correct if a caller ever passes a per-channel mask that differs.
    """
    plane = mask > 0
    while plane.dim() > 2:
        plane = plane.any(dim=0)
    return plane


#: Acceleration families whose masks are not line-structured, so no "band of
#: lines" exists to attribute error to.
#:
#: The authority is still :func:`resolve_line_axis`, which decides from the
#: PLANE's geometry rather than from a name — a name cannot know that
#: ``density_nested`` is line-structured only once ``mask_direction`` is set.
#: This list exists so the audit layer can refuse such an arm at load instead of
#: at its first validation, hours in; it is deliberately the same vocabulary the
#: raise below reports, so the two cannot drift into naming different families.
NON_LINE_ACCELERATION_TYPES: frozenset[str] = frozenset(
    {
        "poisson_disk",
        "random",
        "random_cartesian",
        "variable_density",
        "variable_density_2d_gaussian",
        "radial",
        "spiral",
        "golden_angle",
    }
)

#: Families that are line-structured only when ``undersampling.mask_direction``
#: names the axis; without it they fall back to a 2-D pattern.
DIRECTION_DEPENDENT_ACCELERATION_TYPES: frozenset[str] = frozenset({"density_nested"})


def resolve_line_axis(mask: Tensor) -> str:
    """Which axis this mask's kept bins form complete lines along.

    Returns ``"y"`` when every touched row is fully kept (k_y lines, the usual
    phase-encode case) or ``"x"`` for full columns.

    Raises:
        ValueError: the mask is not line-structured, i.e. some row and some
            column are partially sampled. That is a point pattern or a
            non-Cartesian trajectory, for which a "band of lines" does not
            exist — reported rather than approximated, because the nearest
            approximation (a radial annulus) mixes the sampled interior of a
            kept line with the unsampled bins of a dropped one.
    """
    plane = _squeeze_to_plane(mask)
    for axis, dim in _LINE_AXIS_DIM.items():
        reduce_dim = -1 if dim == -2 else -2
        touched = plane.any(dim=reduce_dim)
        complete = plane.all(dim=reduce_dim)
        if bool(touched.any()) and bool((touched == complete).all()):
            return axis
    kept = int(plane.sum())
    raise ValueError(
        f"mask with {kept} kept bins of {plane.numel()} is not line-structured "
        "along either axis, so it has no band of lines to attribute error to. "
        "This is a point pattern (poisson_disk / random / random_cartesian / "
        "variable_density / variable_density_2d_gaussian) "
        "or a non-Cartesian trajectory (radial / spiral / golden_angle); those "
        "partition by reveal step but need their own band definition. Note the "
        "geometry follows `undersampling.mask_direction` as well as the family "
        "— `density_nested` is line-structured only when a direction is set."
    )


def line_indices(mask: Tensor, axis: str) -> list[int]:
    """Indices of the kept lines, along ``axis``, in ascending order.

    Raises:
        ValueError: ``axis`` is not ``"y"`` or ``"x"``.
    """
    if axis not in _LINE_AXIS_DIM:
        raise ValueError(f"axis must be one of {sorted(_LINE_AXIS_DIM)}, got {axis!r}.")
    plane = _squeeze_to_plane(mask)
    reduce_dim = -1 if _LINE_AXIS_DIM[axis] == -2 else -2
    return torch.nonzero(plane.any(dim=reduce_dim), as_tuple=False).flatten().tolist()
