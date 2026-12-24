"""``get_trajectory`` at its own module (split out of ``trajectories``)."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.physics.trajectories import TrajectoryFactory
from spectramr.infrastructure.physics.trajectory_dispatch import get_trajectory


def test_radial_dispatch_matches_the_factory():
    traj, dcf = get_trajectory("radial", im_size=(16, 16))
    ref, ref_dcf = TrajectoryFactory.get_radial_trajectory((16, 16))
    assert traj.shape == ref.shape and dcf.shape == ref_dcf.shape
    assert (traj == ref).all()


def test_cartesian_is_not_a_nufft_family():
    with pytest.raises(ValueError, match="Unknown trajectory type"):
        get_trajectory("cartesian", im_size=(16, 16))  # type: ignore[arg-type]


def test_density_compensation_has_one_owner():
    from spectramr.infrastructure.physics import nufft_ops, trajectory_dispatch

    assert not hasattr(trajectory_dispatch, "compute_dcf")
    assert callable(nufft_ops.nufft2_dcf)
