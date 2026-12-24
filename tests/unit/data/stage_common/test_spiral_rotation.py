"""``rotation_angles``: the three MRF spiral rotation schedules and the refusal of any other."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.data.stage_common.spiral_rotation import rotation_angles
from spectramr.infrastructure.physics.trajectories import SPIRAL_GOLDEN_ANGLE


def test_schedules_follow_their_definitions():
    golden = rotation_angles("golden_angle", 5, 48, 0)
    linear = rotation_angles("linear", 5, 48, 0)
    assert golden.shape == linear.shape == (5,) and golden.dtype == torch.float32
    assert torch.allclose(golden[1].double(), torch.tensor(SPIRAL_GOLDEN_ANGLE).double(), atol=1e-6)
    assert torch.allclose(linear, torch.arange(5) * (2 * math.pi / 48), atol=1e-6)


def test_the_random_schedule_is_a_function_of_the_seed_alone():
    r1, r2 = rotation_angles("random", 50, 48, 3), rotation_angles("random", 50, 48, 3)
    assert torch.equal(r1, r2)
    assert not torch.equal(r1, rotation_angles("random", 50, 48, 4))
    assert bool(((r1 >= 0) & (r1 < 2 * math.pi)).all())


def test_an_unknown_schedule_raises_naming_the_valid_ones():
    with pytest.raises(ValueError, match="schedule"):
        rotation_angles("spiral_out", 4, 48, 0)
