"""Which way the lines of a mask run, and what an estimate is called after x and y were exchanged."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.scan_axes import COLUMNS, ROWS, in_file_axes, lines_along
from spectramr.infrastructure.physics.scan_fit import Estimate


def test_the_mask_or_the_file_says_how_the_lines_run():
    rows = torch.zeros(8, 8)
    rows[::2] = 1
    assert (lines_along(rows, None), lines_along(rows.mT, None)) == (ROWS, COLUMNS)
    assert lines_along(torch.ones(8, 8), -1.0) == COLUMNS
    with pytest.raises(ValueError, match="state phase_encode_axis"):
        lines_along(torch.ones(8, 8), None)
    with pytest.raises(ValueError, match="in part for phase_encode_axis -1"):
        lines_along(rows, -1.0)
    rows[0, 0] = 0
    with pytest.raises(ValueError, match="in part"):
        lines_along(rows, None)


def test_names_values_and_signs_change_together():
    value = torch.tensor([[1.0, 2.0, 3.0]])
    told = torch.tensor([[True, False, True]])
    one = Estimate(value, value / 10, told, ("mm", "mm", "degrees"), ("x", "y", "turn"))
    back = in_file_axes(one)
    assert back.names == one.names and back.units == one.units
    assert back.value.tolist() == [[2.0, 1.0, -3.0]] and back.told.tolist() == [[False, True, True]]
    torch.testing.assert_close(in_file_axes(back).value, value)
    delay = Estimate(value[:, :1], value[:, :1], told[:, :1], ("us",), ("x",))
    assert in_file_axes(delay).names == ("y",)
