"""Argument checks, windows and constants the plane's spatial stages share."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Number
from typing import Any

import numpy as np
import torch

from spectramr.data.plane_spec.spatial_names import axis_name_to_index, to_tuple

# Identity affine for spatial consistency
_IDENTITY_AFFINE = np.eye(4)


ANATOMICAL_AXES = ("Left", "Right", "Posterior", "Anterior", "Inferior", "Superior")


OVERLAP_MODES = ("crop", "average", "hann")


def hann_window(patch_size) -> torch.Tensor:
    window = torch.ones(1)
    for axis, size in enumerate(patch_size):
        shape = [1, 1, 1]
        shape[axis] = int(size)
        one_d = torch.hann_window(int(size) + 2, periodic=False)[1:-1].view(*shape)
        window = window * one_d
    return window


PADDING_MODES = (
    "empty",
    "edge",
    "wrap",
    "constant",
    "linear_ramp",
    "maximum",
    "mean",
    "median",
    "minimum",
    "reflect",
    "symmetric",
)


def check_padding_mode(mode: str | float | Callable) -> None:
    if not (mode in PADDING_MODES or isinstance(mode, Number) or callable(mode)):
        raise KeyError(
            f'Padding mode "{mode}" not valid. Valid options are {list(PADDING_MODES)},'
            " a number or a function"
        )


def to_triplet(value, name: str = "value") -> tuple:
    if isinstance(value, (int, np.integer)):
        return (value,) * 3
    items = tuple(value)
    if len(items) != 3:
        raise ValueError(f"{name} must be an integer or a sequence of 3, got {value!r}")
    return items


def _parse_axes(axes: int | tuple[int, ...]) -> tuple:
    axes_tuple = to_tuple(axes)
    for axis in axes_tuple:
        valid_number = isinstance(axis, int) and axis in (0, 1, 2)
        if not isinstance(axis, str) and not valid_number:
            message = f'All axes must be 0, 1 or 2, but found "{axis}" with type {type(axis)}'
            raise ValueError(message)
    return axes_tuple


def _ensure_axes_indices(subject: Any, axes: tuple) -> tuple | list:
    if any(isinstance(n, str) for n in axes):
        subject.check_consistent_orientation()
        orientation = subject.get_first_image().orientation
        axes = sorted(3 + axis_name_to_index(orientation, n) for n in axes)
    return axes
