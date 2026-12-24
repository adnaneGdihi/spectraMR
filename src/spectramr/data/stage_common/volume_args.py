"""Argument checks of the volume transforms (torchio's messages), shared by the plane and the
volumes twins: affine, crop-or-pad, elastic, bias field, resample and anisotropy."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Number

import numpy as np
import torch

from spectramr.data.plane_spec.spatial_names import to_tuple


def _parse_scales_isotropic(scales, isotropic: bool) -> None:
    if isotropic and len(to_tuple(scales)) in (3, 6):
        message = (
            'If "isotropic" is True, the value for "scales" must have'
            f' length 1 or 2, but "{to_tuple(scales)}" was passed.'
            " If you want to set isotropic scaling, use a single value or two values as a range"
            " for the scaling factor. Refer to the documentation for more information."
        )
        raise ValueError(message)


def _parse_default_value(value: str | float) -> str | float:
    if isinstance(value, Number) or value in ("minimum", "otsu", "mean"):
        return value
    raise ValueError('Value for default_pad_value must be "minimum", "otsu", "mean" or a number')


def _parse_center(center: str) -> str:
    if center not in ("image", "origin"):
        raise ValueError(f'Center argument must be "image" or "origin", not "{center}"')
    return center


def _parse_pad_label(value) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f'default_pad_label must be a number, but it is "{value}"')
    return float(value)


_SHAPE_HINT = "an int, float, or a sequence of 3 int/float/None values"


def _parse_target_shape(target_shape, units: str) -> tuple:
    if isinstance(target_shape, str):
        raise TypeError(f"target_shape must be {_SHAPE_HINT}, got string {target_shape!r}")
    if isinstance(target_shape, bool):
        raise ValueError(f"target_shape must be {_SHAPE_HINT}, got bool {target_shape!r}")
    if isinstance(target_shape, (int, float)):
        values = [target_shape] * 3
    else:
        try:
            values = list(target_shape)
        except TypeError as e:
            raise ValueError(f"target_shape must be {_SHAPE_HINT}, got {target_shape!r}") from e
        if len(values) != 3:
            raise ValueError(
                f"target_shape must have 3 elements, got {len(values)}: {target_shape!r}"
            )
    result = []
    for v in values:
        if v is None:
            result.append(None)
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(
                f"Each target_shape element must be int, float, or None, got {v!r} ({type(v).__name__})"
            )
        if v <= 0:
            raise ValueError(f"target_shape values must be positive, got {v!r}")
        if units == "voxels":
            if isinstance(v, float) and not v.is_integer():
                raise ValueError(
                    f"target_shape must contain integers when units='voxels', got {v!r}"
                )
            result.append(int(v))
        else:
            result.append(float(v))
    return tuple(result)


def _check_consistent_space(subject) -> None:
    try:
        subject.check_consistent_affine()
        subject.check_consistent_spatial_shape()
    except RuntimeError as e:
        raise RuntimeError(
            "As described above, some images in the subject are not in the same space."
            " You probably can use the transforms ToCanonical and Resample to fix this."
        ) from e


def _parse_num_control_points(num_control_points) -> None:
    for axis, number in enumerate(num_control_points):
        if not isinstance(number, int) or number < 4:
            message = (
                f"The number of control points for axis {axis} must be"
                f" an integer greater than 3, not {number}"
            )
            raise ValueError(message)


def _parse_max_displacement(max_displacement) -> None:
    for axis, number in enumerate(max_displacement):
        if not isinstance(number, Number) or number < 0:
            message = (
                "The maximum displacement at each control point"
                f" for axis {axis} must be"
                f" a number greater or equal to 0, not {number}"
            )
            raise ValueError(message)


def _parse_order(order):
    if not isinstance(order, int):
        raise TypeError(f"Order must be an int, not {type(order)}")
    if order < 0:
        raise ValueError(f"Order must be a positive int, not {order}")
    return order


_BAD_TARGET = "Target must be a string, a positive number or a sequence of positive numbers, not "


def _parse_spacing(spacing) -> tuple[float, float, float]:
    if isinstance(spacing, (int, float)):
        result = (float(spacing),) * 3
    elif isinstance(spacing, np.ndarray):
        flat = list(spacing.flat)
        if len(flat) != 3:
            raise ValueError(f"{_BAD_TARGET}{type(spacing)}")
        result = tuple(float(v) for v in flat)
    elif isinstance(spacing, Sequence):
        if len(spacing) != 3 or not all(isinstance(v, (int, float)) for v in spacing):
            raise ValueError(f"{_BAD_TARGET}{type(spacing)}")
        result = tuple(float(v) for v in spacing)
    else:
        raise ValueError(f"{_BAD_TARGET}{type(spacing)}")
    if any(value <= 0 for value in result):
        raise ValueError(f'Spacing must be strictly positive, not "{spacing}"')
    return result


def check_affine(affine_name: str, image):
    if not isinstance(affine_name, str):
        raise TypeError(f"Affine name argument must be a string, not {type(affine_name)}")
    if affine_name in image:
        matrix = image[affine_name]
        if not isinstance(matrix, (np.ndarray, torch.Tensor)):
            raise TypeError(
                f"The affine matrix must be a NumPy array or PyTorch tensor, not {type(matrix)}"
            )
        if matrix.shape != (4, 4):
            raise ValueError(f"The affine matrix shape must be (4, 4), not {matrix.shape}")


def check_affine_key_presence(affine_name: str, subject):
    if not any(affine_name in image for image in subject.get_images(intensity_only=False)):
        raise ValueError(
            f'An affine name was given ("{affine_name}"), but it was not found'
            " in any image in the subject"
        )


def parse_axes(axes: int | tuple[int, ...]):
    axes_tuple = to_tuple(axes)
    for axis in axes_tuple:
        if not isinstance(axis, int) or axis not in (0, 1, 2):
            raise ValueError("All axes must be 0, 1 or 2")
    return axes_tuple
