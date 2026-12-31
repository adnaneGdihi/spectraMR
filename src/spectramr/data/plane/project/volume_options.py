"""The option checks the volume steps share; every refusal names the step and the option."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

__all__ = ["names_of", "not_negative", "one_of", "positive", "whole"]


def names_of(user: str, option: str, value: Any, *, some: bool = False) -> tuple[str, ...]:
    """A list of image names, none twice; at least one when ``some``."""
    if isinstance(value, str) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{user}: {option} is a list of image names, got {value!r}")
    if len(set(value)) != len(value):
        raise ValueError(f"{user}: {option} names an image twice: {list(value)}")
    if some and not value:
        raise ValueError(f"{user}: {option} names no image")
    return tuple(value)


def one_of(user: str, option: str, value: Any, known: Sequence[Any]) -> Any:
    if isinstance(value, bool) or value not in known:
        raise ValueError(f"{user}: {option} must be one of {list(known)}, got {value!r}")
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def positive(user: str, **options: Any) -> None:
    """Refuse an option that is not a positive finite number."""
    for option, value in options.items():
        if not _is_number(value) or not value > 0:
            raise ValueError(f"{user}: {option} must be a positive number, got {value!r}")


def not_negative(user: str, **options: Any) -> None:
    """Refuse an option that is not a finite number of 0 or more."""
    for option, value in options.items():
        if not _is_number(value) or value < 0:
            raise ValueError(f"{user}: {option} must be a number >= 0, got {value!r}")


def whole(user: str, least: int, **options: Any) -> None:
    """Refuse an option that is not a whole number of ``least`` or more, or a list of them."""
    for option, value in options.items():
        every = value if isinstance(value, list | tuple) else (value,)
        if not every or any(type(n) is not int or n < least for n in every):
            one = (
                "one or more whole numbers" if isinstance(value, list | tuple) else "a whole number"
            )
            raise ValueError(f"{user}: {option} must be {one} >= {least}, got {value!r}")
