"""What a ``read`` call asks for: the ``Selector`` and the index helpers that build one."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from types import EllipsisType

Index = tuple[int | slice | EllipsisType, ...]

#: ``Selector.float_dtype`` values: every DICOM sample in that float, rescaled as NumPy does in it.
FLOAT_DTYPES = ("float32", "float64")
#: ``Selector.mode`` values: ``"L"`` is Pillow's ``convert("L")`` of any PNG or JPEG kind.
MODES = ("L",)


@dataclass(frozen=True)
class Selector:
    """What to read: ``index`` is a basic NumPy index on the stored array, ``key`` a container path.

    ``include`` names ISMRMRD non-imaging categories to keep, ``float_dtype`` the DICOM or NIfTI output float
    and ``mode`` the PNG conversion; a reader that takes one of them raises when it is set.
    """

    index: Index = ()
    key: str | None = None
    include: tuple[str, ...] = ()
    float_dtype: str | None = None
    mode: str | None = None

    def __post_init__(self) -> None:
        if self.float_dtype is not None and self.float_dtype not in FLOAT_DTYPES:
            raise ValueError(
                f"float_dtype is one of {FLOAT_DTYPES} or None; got {self.float_dtype!r}"
            )
        if self.mode is not None and self.mode not in MODES:
            raise ValueError(f"mode is one of {MODES} or None; got {self.mode!r}")


def as_selector(selector: Selector | Index | int | None) -> Selector:
    if selector is None:
        return Selector()
    if isinstance(selector, Selector):
        return selector
    return Selector(index=selector if isinstance(selector, tuple) else (selector,))


def slice_index_tuple(slice_index: int | None) -> tuple[int, ...]:
    """The selector index for ``slice_index`` (``()`` when ``None``); a negative index raises ``IndexError``."""
    if slice_index is None:
        return ()
    index = operator.index(slice_index)
    if index < 0:
        raise IndexError(f"Slice index {index} is negative")
    return (index,)


__all__ = ["FLOAT_DTYPES", "MODES", "Index", "Selector", "as_selector", "slice_index_tuple"]
