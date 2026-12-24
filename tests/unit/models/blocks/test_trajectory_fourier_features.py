"""TrajectoryFourierFeatures: positive features, seeded, in their own module."""

import torch

from spectramr.models.blocks.trajectory_fourier_features import TrajectoryFourierFeatures


def test_features_are_positive_and_seeded() -> None:
    coords = torch.rand(2, 2, 16)
    a = TrajectoryFourierFeatures(num_features=8, seed=3)(coords)
    b = TrajectoryFourierFeatures(num_features=8, seed=3)(coords)
    assert a.shape == (2, 8, 16)
    assert bool((a > 0).all())
    assert torch.equal(a, b)
