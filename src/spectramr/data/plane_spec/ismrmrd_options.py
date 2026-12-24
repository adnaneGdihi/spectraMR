"""The ``ismrmrd_kspace`` route's refusals and ``DatasetIndex`` options, from config alone.

The plane shell and ``build_plane_spec`` call :func:`ismrmrd_block` and :func:`ismrmrd_options`.
The source ``ismrmrd`` reads the files and hands its adjoint head the image size and the
coordinate columns and scales per item (``datasets/ismrmrd_geometry.rs``), so ``im_size`` and
``trajectory_scale`` are source options, each a number (or ``[H, W]``) or ``'reconspace'``; the
density compensation goes to the head as ``head.NufftAdjointRecon.density_compensation``.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.precision import PrecisionPlan, precision_options

FAMILY = "ismrmrd"
#: The adjoint head stage the per-arm recon options go to.
RECON_STAGE = "NufftAdjointRecon"
#: The value that reads a size or scale off the file header's reconSpace.
RECONSPACE = "reconspace"


def enabled(block: Any) -> Any:
    """``block``, refused when absent or off, as the owner's dataset refuses it."""
    if block is None or not block.enabled:
        raise ValueError("IsmrmrdKspaceDataset requires data.ismrmrd.enabled=true.")
    return block


def ismrmrd_block(data: Any) -> Any:
    """``data.ismrmrd``, refused when off."""
    return enabled(getattr(data, "ismrmrd", None))


def _reconspace_or(value: Any, cast: Any) -> Any:
    return RECONSPACE if value == RECONSPACE else cast(value)


def ismrmrd_options(block: Any, precision: PrecisionPlan) -> list[tuple[str, Any]]:
    """``include``, ``im_size`` when declared, ``trajectory_scale``, ``paired_trajectory``, the
    head's density compensation, then the precision pair."""
    options: list[tuple[str, Any]] = [("include", [str(c) for c in block.include])]
    if block.im_size is not None:
        size = _reconspace_or(block.im_size, lambda v: [int(v[0]), int(v[1])])
        options.append(("im_size", size))
    options += [
        ("trajectory_scale", _reconspace_or(block.trajectory_scale, float)),
        ("paired_trajectory", bool(block.emit_paired_trajectory)),
        (f"head.{RECON_STAGE}.density_compensation", str(block.density_compensation)),
    ]
    return [*options, *precision_options(precision)]


def reconspace_scale(block: Any) -> Any:
    """``block``, refused when its ``trajectory_scale`` is a number. The route's only data (kasper,
    the vf_35 arms) stores k in rad/m, which one factor does not turn into radians per voxel; the
    source refuses a number on such a header at construction, and an arm is refused here."""
    if block.trajectory_scale != RECONSPACE:
        raise PlaneRefused(
            "dataset",
            "ismrmrd_kspace",
            "trajectory_scale",
            f"data.ismrmrd.trajectory_scale {block.trajectory_scale!r} is a number, and the "
            "ismrmrd_kspace route's files store k in rad/m, which one factor does not convert "
            "to radians per voxel: declare trajectory_scale: reconspace and im_size: reconspace.",
        )
    return block


def ismrmrd_split(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    """The spec's item: the same options for every role group; a numeric scale is refused."""
    del validation
    return FAMILY, ismrmrd_options(reconspace_scale(ismrmrd_block(data)), precision)
