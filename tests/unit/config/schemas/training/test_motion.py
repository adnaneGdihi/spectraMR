"""MotionConfig: the single-task control knob."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.motion import MotionConfig


def test_fixed_trajectory_seed_defaults_to_meta_training() -> None:
    assert MotionConfig().fixed_trajectory_seed is None


def test_fixed_trajectory_seed_accepts_a_seed() -> None:
    assert MotionConfig(fixed_trajectory_seed=42).fixed_trajectory_seed == 42


def test_negative_seed_and_unknown_keys_raise() -> None:
    with pytest.raises(ValidationError):
        MotionConfig(fixed_trajectory_seed=-1)
    with pytest.raises(ValidationError):
        MotionConfig(fixed_trajectory=True)


def test_every_advertised_motion_type_is_one_the_generator_implements() -> None:
    from spectramr.config.schemas.training.motion import VALID_MOTION_TYPES
    from spectramr.infrastructure.physics.kinematic_forward import KinematicForwardOperator

    op = SimpleNamespace(num_readout_lines=64)  # the only state the generator reads
    for kind in VALID_MOTION_TYPES:
        assert MotionConfig(motion_type=kind).motion_type == kind
        theta = KinematicForwardOperator.generate_random_motion(op, batch_size=2, motion_type=kind)
        assert theta.shape == (2, 3, 64)


@pytest.mark.parametrize("kind", ["abrupt", "respiratory", "cardiac", "rigid", "elastic"])
def test_a_motion_type_the_generator_does_not_implement_is_rejected_at_load(kind: str) -> None:
    with pytest.raises(ValidationError):
        MotionConfig(motion_type=kind)
