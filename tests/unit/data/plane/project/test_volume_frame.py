"""What an image must be to be registered or skull-stripped."""

import numpy as np
import pytest
import torch

from spectramr.data.plane.project.volume_frame import grid_of, real_volume
from tests.unit.data.plane.project._head import SIZE, affine


def test_the_grid_keeps_the_header_position():
    np.testing.assert_allclose(grid_of("t", "input", affine((5.0, 0.0, 0.0)), SIZE).affine,
                               affine((5.0, 0.0, 0.0)))  # fmt: skip


@pytest.mark.parametrize(
    ("matrix", "size", "message"),
    [(np.eye(4), SIZE, "identity affine"), (affine(), (64, 72, 1), "whole volume")],
)
def test_no_position_or_no_volume_is_refused(matrix, size, message):
    with pytest.raises(ValueError, match=f"t: 'input' .*{message}"):
        grid_of("t", "input", matrix, size)


def test_channels_become_one_magnitude_and_complex_is_refused():
    x = torch.stack([torch.full((8, 8, 8), 3.0), torch.full((8, 8, 8), 4.0)])
    assert torch.equal(real_volume("t", "input", x), torch.full((8, 8, 8), 5.0))
    assert torch.equal(real_volume("t", "input", -x[:1]), -x[0])
    with pytest.raises(ValueError, match="is complex"):
        real_volume("t", "input", torch.complex(x, x))
