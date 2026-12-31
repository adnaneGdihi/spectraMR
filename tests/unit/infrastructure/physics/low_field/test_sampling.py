"""Sampling through affines: a linear image has a closed form at every voxel."""

from typing import Any, cast

import pytest
import torch

from spectramr.infrastructure.physics.low_field.displacement import EXPONENTS
from spectramr.infrastructure.physics.low_field.sampling import half_fov_mm, sample_on_grid

SHAPE = (4, 6, 5)


def _source():
    """``x + 2 y + 3 z`` in RAS mm on a 1 mm grid stored back to front along y."""
    affine = torch.tensor(
        [[1.0, 0, 0, -30], [0, -1.0, 0, 30], [0, 0, 1.0, -30], [0, 0, 0, 1]], dtype=torch.float64
    )
    i, j, k = torch.meshgrid(*[torch.arange(61.0)] * 3, indexing="ij")
    return (i - 30) + 2 * (30 - j) + 3 * (k - 30), affine


def _grid():
    return torch.tensor(
        [[0, 0, 2.0, -4], [0, -2.0, 0, 5], [5.0, 0, 0, -7.5], [0, 0, 0, 1]], dtype=torch.float64
    )


def _expected(shift=(0.0, 0.0, 0.0)):
    s, r, c = torch.meshgrid(*[torch.arange(float(n)) for n in SHAPE], indexing="ij")
    return (2 * c - 4 + shift[0]) + 2 * (5 - 2 * r + shift[1]) + 3 * (5 * s - 7.5 + shift[2])


def test_a_voxel_average_of_a_linear_image_is_its_value_at_the_centre():
    volume, affine = _source()
    out = sample_on_grid([(volume[None], affine)], _grid(), SHAPE, subsamples=(6, 2, 2))
    assert torch.allclose(out[0], _expected(), atol=1e-3)


def test_a_constant_displacement_and_a_pose_move_the_reading_point():
    volume, affine = _source()
    d = torch.zeros(20, 3)
    d[EXPONENTS.index((0, 0, 0))] = torch.tensor([1.5, -2.0, 0.5])
    kinds = {"subsamples": (6, 2, 2)}
    moved = sample_on_grid(
        [(volume[None], affine)], _grid(), SHAPE, displacement=d, **cast(dict[str, Any], kinds)
    )
    assert torch.allclose(moved[0], _expected((1.5, -2.0, 0.5)), atol=1e-3)
    pose = torch.eye(4, dtype=torch.float64)
    pose[:3, 3] = torch.tensor([1.5, -2.0, 0.5])
    posed = sample_on_grid(
        [(volume[None], affine)], _grid(), SHAPE, pose=pose, **cast(dict[str, Any], kinds)
    )
    assert torch.allclose(posed, moved, atol=1e-3)


def test_the_voxel_average_does_not_depend_on_the_chunk():
    volume, affine = torch.rand(1, 61, 61, 61), _source()[1]
    a, b = (
        sample_on_grid([(volume, affine)], _grid(), SHAPE, subsamples=(6, 2, 2), slices_at_once=n)
        for n in (1, 4)
    )
    assert torch.allclose(a, b, atol=1e-6)
    fine = sample_on_grid(
        [(volume, affine)], _grid(), SHAPE, subsamples=(6, 2, 2), average_inplane=False
    )
    assert fine.shape == (1, 4, 12, 10)


def test_an_oblique_grid_raises():
    grid = _grid()
    assert half_fov_mm(grid, SHAPE).tolist() == [5.0, 6.0, 10.0]
    grid[0, 1] = 1.0
    with pytest.raises(ValueError, match="aligned"):
        half_fov_mm(grid, SHAPE)
