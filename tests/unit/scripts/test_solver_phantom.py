"""The shared phantom pieces, against the library's NUFFT and the FFT owner."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics.nufft import dispatch as nufft

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "data"))
import solver_phantom as phantom  # ty: ignore[import-not-found]

SIZE = 24


def _object() -> np.ndarray:
    return phantom.coil_maps(SIZE, 3) * phantom.ellipse(SIZE, 0.2, -0.3, 0.5, 0.3)


def test_the_maps_have_unit_power_and_the_ellipse_lies_where_it_is_said_to() -> None:
    assert np.allclose((np.abs(phantom.coil_maps(SIZE, 3)) ** 2).sum(0), 1)
    at = np.argwhere(phantom.ellipse(SIZE, 0.2, -0.3, 0.5, 0.3)).mean(0) / (SIZE / 2) - 1
    assert at == pytest.approx([0.2, -0.3], abs=0.05)


def test_the_exact_samples_are_those_of_the_nufft() -> None:
    images, trajectory = _object(), phantom.golden_radial(np.arange(5), SIZE)
    assert np.abs(trajectory).max() == pytest.approx(np.pi)
    exact = phantom.exact_samples(images, trajectory, block=37)
    given = torch.from_numpy(images.astype(np.complex64))[None]
    fast = nufft.forward(nufft.DEFAULT, given, torch.from_numpy(trajectory).float())[0].numpy()
    assert np.abs(exact - fast).max() < 1e-3 * np.abs(exact).max()


def test_on_the_grid_they_are_the_centred_fft() -> None:
    images = _object()
    at = phantom.centred(SIZE) * 2 * np.pi / SIZE
    trajectory = np.stack([np.repeat(at, SIZE), np.tile(at, SIZE)])
    exact = phantom.exact_samples(images, trajectory).reshape(images.shape) / SIZE
    assert np.allclose(exact, phantom.kspace_of(images))


def test_a_uniform_field_turns_every_sample_by_its_own_time() -> None:
    images, trajectory = _object(), phantom.golden_radial(np.arange(2), SIZE)
    times = np.linspace(0, 0.01, trajectory.shape[1])
    still = phantom.exact_samples(images, trajectory)
    turned = phantom.exact_samples(images, trajectory, np.full((SIZE, SIZE), 30.0), times)
    assert np.allclose(turned, still * np.exp(2j * np.pi * 30 * times))


def test_the_noise_has_the_level_of_each_part() -> None:
    drawn = phantom.noise(np.random.default_rng(0), (200, 200), 0.3)
    assert [drawn.real.std(), drawn.imag.std()] == pytest.approx([0.3, 0.3], rel=0.02)
