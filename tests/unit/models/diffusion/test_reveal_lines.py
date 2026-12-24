"""Line-axis resolution of a Cartesian line mask."""

import pytest
import torch

from spectramr.models.diffusion.reveal_lines import line_indices, resolve_line_axis


def _row_mask() -> torch.Tensor:
    mask = torch.zeros(8, 8, dtype=torch.bool)
    mask[[1, 4]] = True
    return mask


def test_row_mask_resolves_to_y_and_lists_its_rows() -> None:
    mask = _row_mask()
    assert resolve_line_axis(mask) == "y"
    assert line_indices(mask, "y") == [1, 4]


def test_unknown_axis_raises() -> None:
    with pytest.raises(ValueError, match="axis must be one of"):
        line_indices(_row_mask(), "z")
