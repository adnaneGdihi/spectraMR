"""Interpolation names and anatomical axis names shared by the plane's spatial transforms."""

from __future__ import annotations

from collections.abc import Iterable

#: Accepted ``image_interpolation`` / ``label_interpolation`` names.
INTERPOLATIONS = (
    "nearest",
    "linear",
    "bspline",
    "gaussian",
    "label_gaussian",
    "hamming",
    "cosine",
    "welch",
    "lanczos",
    "blackman",
)


def to_tuple(value, length: int = 1) -> tuple:
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return tuple(value)
    return length * (value,)


def parse_interpolation(interpolation: str) -> str:
    if not isinstance(interpolation, str):
        raise TypeError(f"Interpolation must be a string, not {type(interpolation)}")
    interpolation = interpolation.lower()
    if interpolation in INTERPOLATIONS:
        return interpolation
    message = (
        f'Interpolation "{interpolation}" of type {type(interpolation)}'
        f" must be a string among the supported values: {list(INTERPOLATIONS)}"
    )
    raise ValueError(message)


def axis_name_to_index(orientation: tuple[str, str, str], axis: str) -> int:
    """Negative index of a named anatomical axis (``'Left'``, ``'S'``...), as torchio's Image."""
    if not isinstance(axis, str):
        raise ValueError("Axis must be a string")
    axis = axis[0].upper()
    if axis in "TB":
        return -2
    opposite = {"L": "R", "R": "L", "A": "P", "P": "A", "I": "S", "S": "I"}
    if axis in orientation:
        return -3 + orientation.index(axis)
    if axis not in opposite:
        raise ValueError(f'Axis "{axis}" is not a valid anatomical axis')
    return -3 + orientation.index(opposite[axis])


class InterpolationMixin:
    """The interpolation parser torchio hangs on its ``Transform`` base class."""

    parse_interpolation = staticmethod(parse_interpolation)


__all__ = [
    "INTERPOLATIONS",
    "InterpolationMixin",
    "axis_name_to_index",
    "parse_interpolation",
    "to_tuple",
]
