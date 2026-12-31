"""The values between steps: axes, grids, column types."""

import numpy as np
import pytest
import torch

from spectramr.data.analysis import Gradients, Image, Sequence, Table

AFFINE = np.diag([2.0, 3.0, 4.0, 1.0])


def test_an_image_changes_axes_without_losing_its_place() -> None:
    image = Image(torch.arange(120.0).reshape(2, 3, 4, 5), AFFINE, tr_s=2.0, header={"tr": 2.0})
    assert image.first.shape == (5, 2, 3, 4) and image.voxel_mm == (2.0, 3.0, 4.0)
    back = image.last(image.first * 2, reference_s=1.0)
    assert torch.equal(back.data, image.data * 2)
    assert (back.tr_s, back.reference_s, back.header) == (2.0, 1.0, {})
    assert (back.untimed().tr_s, back.untimed().reference_s) == (None, None)
    volume = Image(torch.zeros(2, 3, 4), AFFINE)
    assert volume.first is volume.data and volume.last(volume.data).shape == (2, 3, 4)
    assert image.grid.size == (2, 3, 4)
    np.testing.assert_allclose(image.grid.points(np.array([1, 1, 1])), [-2, -3, 4])  # LPS


def test_columns_by_type() -> None:
    table = Table({"trial_type": (1.0, "go"), "onset": (0.0, 2.5)})
    assert table.text("trial_type") == ("1", "go")  # a condition named 1 stays 1
    assert table.numbers("onset").tolist() == [0.0, 2.5]
    with pytest.raises(ValueError, match=r"no column 'duration'; it has \['trial_type', 'onset'\]"):
        table.numbers("duration")
    made = Table.of(("a", "b"), torch.tensor([[1, 2], [3, 4]]))
    assert made.columns == {"a": (1.0, 3.0), "b": (2.0, 4.0)}
    np.testing.assert_array_equal(made.matrix(), [[1, 2], [3, 4]])


def test_gradients_turn_there_and_back() -> None:
    table = Gradients(np.array([0.0, 1000]), np.array([[0, 0, 0], [0.6, 0.0, 0.8]]))
    grid = Image(torch.zeros(2, 2, 2), AFFINE).grid
    lps = table.lps(grid)
    # FSL flips x for a positive determinant, and RAS to LPS flips it back.
    np.testing.assert_allclose(lps[1], [0.6, 0, 0.8])
    np.testing.assert_allclose(table.turned(lps, grid).bvecs, table.bvecs, atol=1e-12)


def test_a_sequence_gives_its_gradients_as_a_tensor() -> None:
    class Parsed:
        def gradients(self, dt_s):
            return np.full((int(0.001 / dt_s), 3), 0.01)

    assert Sequence(Parsed(), "cpu").gradients(1e-4).shape == (10, 3)
