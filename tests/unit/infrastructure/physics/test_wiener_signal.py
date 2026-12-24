"""The Wiener-gain DC's measurement-derived powers: the relative power floor."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.wiener_signal import relative_power_floor

pytestmark = pytest.mark.unit


def test_the_floor_is_eps_times_the_mean_measured_power_per_sample():
    power = torch.tensor([1.0, 3.0, 100.0, 5.0]).view(1, 1, 2, 2).repeat(2, 1, 1, 1)
    power[1] *= 4.0
    support = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 1, 2, 2)
    floor = relative_power_floor(power, support, 1e-8)
    assert floor.shape == (2, 1, 1, 1)
    torch.testing.assert_close(floor.flatten(), torch.tensor([2e-8, 8e-8]))


def test_an_all_zero_sample_keeps_a_positive_floor():
    floor = relative_power_floor(torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2), 1e-8)
    assert bool(floor > 0)
