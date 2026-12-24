"""Selector: an unknown DICOM float or PNG mode raises; the index helpers build the tuple."""

from __future__ import annotations

import pytest

from spectramr.data.readers.selector import Selector, as_selector, slice_index_tuple


@pytest.mark.parametrize(
    ("field", "value"), [("float_dtype", "float16"), ("float_dtype", "f4"), ("mode", "RGB")]
)
def test_an_unknown_float_dtype_or_mode_raises(field, value) -> None:
    with pytest.raises(ValueError, match=rf"{field} is one of .*got '{value}'"):
        Selector(**{field: value})


def test_as_selector_wraps_an_int_or_a_tuple() -> None:
    assert as_selector(None) == Selector()
    assert as_selector(3) == Selector(index=(3,))
    assert as_selector((1, slice(0, 2))) == Selector(index=(1, slice(0, 2)))


def test_slice_index_tuple_refuses_a_negative_index() -> None:
    assert slice_index_tuple(None) == ()
    assert slice_index_tuple(2) == (2,)
    with pytest.raises(IndexError, match="negative"):
        slice_index_tuple(-1)
