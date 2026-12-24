"""Parameter and mask helpers of torchio's ``Transform``/``RandomTransform``, as module functions.

Type-agnostic: the plane's and the volumes' transforms both bind them. The label-map mask helper
checks its own backend's ``LabelMap`` and stays with each backend.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeGuard, cast

import numpy as np
import torch

from spectramr.data.plane_spec.spatial_args import ANATOMICAL_AXES

TypeNumber = int | float
TypeRangeFloat = float | tuple[float, float]
TypeSextetFloat = tuple[float, float, float, float, float, float]
TypeTripletFloat = tuple[float, float, float]
TypeCallable = Callable[[torch.Tensor], torch.Tensor]
TypeSixBounds = tuple[int, int, int, int, int, int]
TypeBounds = int | Sequence[int] | None
TypeMaskingMethod = str | TypeCallable | TypeBounds | None


def _parse_range(
    nums_range: TypeNumber | tuple[TypeNumber, TypeNumber],
    name: str,
    min_constraint: TypeNumber | None = None,
    max_constraint: TypeNumber | None = None,
    type_constraint: type[int] | type[float] | None = None,
) -> tuple[TypeNumber, TypeNumber]:
    if isinstance(nums_range, (int, float)):  # single number given
        if nums_range < 0:
            raise ValueError(
                f"If {name} is a single number, it must be positive, not {nums_range}",
            )
        if min_constraint is not None and nums_range < min_constraint:
            raise ValueError(
                f"If {name} is a single number, it must be greater"
                f" than {min_constraint}, not {nums_range}",
            )
        if max_constraint is not None and nums_range > max_constraint:
            raise ValueError(
                f"If {name} is a single number, it must be smaller"
                f" than {max_constraint}, not {nums_range}",
            )
        if type_constraint is not None and not isinstance(nums_range, type_constraint):
            raise ValueError(
                f"If {name} is a single number, it must be of"
                f" type {type_constraint}, not {nums_range}",
            )
        min_range = -nums_range if min_constraint is None else min_constraint
        return (min_range, nums_range)
    message = f"If {name} is not a single number, it must be a sequence of len 2, not {nums_range}"
    try:
        values = tuple(nums_range)
    except TypeError as err:
        raise ValueError(message) from err
    if len(values) != 2:
        raise ValueError(message)
    min_value, max_value = values
    if not isinstance(min_value, (int, float)) or not isinstance(max_value, (int, float)):
        raise ValueError(f"{name} values must be numbers, not {nums_range}")
    if min_value > max_value:
        raise ValueError(
            f"If {name} is a sequence, the second value must be"
            f" equal or greater than the first, but it is {nums_range}",
        )
    if min_constraint is not None and min_value < min_constraint:
        raise ValueError(
            f"If {name} is a sequence, the first value must be greater"
            f" than {min_constraint}, but it is {min_value}",
        )
    if max_constraint is not None and max_value > max_constraint:
        raise ValueError(
            f"If {name} is a sequence, the second value must be"
            f" smaller than {max_constraint}, but it is {max_value}",
        )
    if type_constraint is not None and not (
        isinstance(min_value, type_constraint) and isinstance(max_value, type_constraint)
    ):
        raise ValueError(
            f'If "{name}" is a sequence, its values must be of'
            f' type "{type_constraint}", not "{type(nums_range)}"',
        )
    return min_value, max_value


def to_range(n: TypeNumber, around: float | None) -> tuple[float, float]:
    if around is None:
        return 0.0, float(n)
    else:
        return float(around - n), float(around + n)


def parse_params(
    self,
    params: TypeNumber | Sequence[TypeNumber],
    around: float | None,
    name: str,
    make_ranges: bool = True,
    min_constraint: TypeNumber | None = None,
    max_constraint: TypeNumber | None = None,
    type_constraint: type[int] | type[float] | None = None,
) -> tuple[float, float, float, float, float, float] | tuple[float, ...]:
    if isinstance(params, torch.Tensor):
        params_tuple = tuple(float(param) for param in params.reshape(-1))
    elif isinstance(params, np.ndarray):
        params_tuple = tuple(float(param) for param in np.ravel(params))
    elif isinstance(params, Sequence):
        params_sequence = cast(Sequence[TypeNumber], params)
        params_tuple = tuple(float(param) for param in params_sequence)
    else:
        params_tuple = (float(params),)
    # d or (a, b)
    if len(params_tuple) == 1 or (len(params_tuple) == 2 and make_ranges):
        params_tuple *= 3  # (d, d, d) or (a, b, a, b, a, b)
    if len(params_tuple) == 3 and make_ranges:  # (a, b, c)
        items = [self.to_range(n, around) for n in params_tuple]
        # (-a, a, -b, b, -c, c) or (1-a, 1+a, 1-b, 1+b, 1-c, 1+c)
        params_tuple = tuple(n for prange in items for n in prange)
    if make_ranges:
        if len(params_tuple) != 6:
            message = (
                f'If "{name}" is a sequence, it must have length 2, 3 or 6, not {len(params_tuple)}'
            )
            raise ValueError(message)
        for param_range in zip(
            params_tuple[::2],
            params_tuple[1::2],
            strict=True,
        ):
            self._parse_range(
                cast(tuple[float, float], param_range),
                name,
                min_constraint=min_constraint,
                max_constraint=max_constraint,
                type_constraint=type_constraint,
            )
        a, b, c, d, e, f = params_tuple
        return a, b, c, d, e, f
    return params_tuple


def parse_bounds(bounds_parameters: TypeBounds) -> TypeSixBounds | None:
    if bounds_parameters is None:
        return None
    if isinstance(bounds_parameters, int):
        values: tuple[int, ...] = (bounds_parameters,)
    else:
        values = tuple(bounds_parameters)

    # Check that numbers are integers
    for number in values:
        if not isinstance(number, (int, np.integer)) or number < 0:
            message = (
                "Bounds values must be integers greater or equal to zero,"
                f' not "{bounds_parameters}" of type {type(number)}'
            )
            raise ValueError(message)
    bounds_parameters_tuple = tuple(int(n) for n in values)
    bounds_parameters_length = len(bounds_parameters_tuple)
    if bounds_parameters_length == 6:
        i0, i1, j0, j1, k0, k1 = bounds_parameters_tuple
        return i0, i1, j0, j1, k0, k1
    if bounds_parameters_length == 1:
        (value,) = bounds_parameters_tuple
        return value, value, value, value, value, value
    if bounds_parameters_length == 3:
        i, j, k = bounds_parameters_tuple
        return i, i, j, j, k, k
    message = (
        "Bounds parameter must be an integer or a tuple of"
        f" 3 or 6 integers, not {bounds_parameters_tuple}"
    )
    raise ValueError(message)


def ones(tensor: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(tensor, dtype=torch.bool)


def mean(tensor: torch.Tensor) -> torch.Tensor:
    mask = tensor > tensor.float().mean()
    return mask


def get_mask_from_anatomical_label(
    anatomical_label: str,
    tensor: torch.Tensor,
) -> torch.Tensor:
    # Assume the image is in RAS orientation
    anatomical_label = anatomical_label.capitalize()
    if anatomical_label not in ANATOMICAL_AXES:
        message = f"Anatomical label must be one of {ANATOMICAL_AXES} not {anatomical_label}"
        raise ValueError(message)
    mask = torch.zeros_like(tensor, dtype=torch.bool)
    _, width, height, depth = tensor.shape
    slices = {
        "Right": (slice(None), slice(width // 2, None)),
        "Left": (slice(None), slice(None, width // 2)),
        "Anterior": (slice(None), slice(None), slice(height // 2, None)),
        "Posterior": (slice(None), slice(None), slice(None, height // 2)),
        "Superior": (slice(None), slice(None), slice(None), slice(depth // 2, None)),
        "Inferior": (slice(None), slice(None), slice(None), slice(None, depth // 2)),
    }
    mask[slices[anatomical_label]] = True
    return mask


def get_mask_from_bounds(
    self,
    bounds_parameters: TypeBounds,
    tensor: torch.Tensor,
) -> torch.Tensor:
    bounds_parameters = self.parse_bounds(bounds_parameters)
    assert bounds_parameters is not None
    low = bounds_parameters[::2]
    high = bounds_parameters[1::2]
    i0, j0, k0 = low
    i1, j1, k1 = np.array(tensor.shape[1:]) - high
    mask = torch.zeros_like(tensor, dtype=torch.bool)
    mask[:, i0:i1, j0:j1, k0:k1] = True
    return mask


def _is_mask_callable(
    masking_method: object,
) -> TypeGuard[TypeCallable]:
    return callable(masking_method)


def parse_degrees(
    self,
    degrees: TypeRangeFloat,
) -> tuple[float, float]:
    return self._parse_range(degrees, "degrees")


def parse_translation(
    self,
    translation: TypeRangeFloat,
) -> tuple[float, float]:
    return self._parse_range(translation, "translation")


def sample_uniform_sextet(params: TypeSextetFloat) -> TypeTripletFloat:
    results = []
    for a, b in zip(params[::2], params[1::2], strict=True):
        results.append(torch.FloatTensor(1).uniform_(a, b).item())
    sx, sy, sz = results
    return sx, sy, sz
