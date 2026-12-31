"""The T1 phantom: the gold-standard fit and the gridding of spokes into frames, on planted data."""

from __future__ import annotations

import numpy as np
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.nufft import dispatch as nufft
from tests.unit.data._series_items import load

build = load("build_ir_flash_t1_items")
SIZE, COILS = build.SIZE, build.COILS


def _coils(size: int, count: int) -> np.ndarray:
    row, col = np.meshgrid(*[np.linspace(-1, 1, size)] * 2, indexing="ij")
    turn = 2 * np.pi * np.arange(count)[:, None, None] / count
    near = np.exp(-((row - np.cos(turn)) ** 2 + (col - np.sin(turn)) ** 2))
    return near * np.exp(1j * (np.cos(turn) * col + turn))


def test_the_fit_needs_neither_the_inversion_nor_the_recovery_to_be_complete() -> None:
    t1 = np.geomspace(100, 3000, 40)
    a, b = 1.1 * np.exp(0.3j), -1.6 * np.exp(0.3j)
    signal = a + b * np.exp(-build.INVERSION_MS[:, None] / t1)
    assert np.allclose(build.recovery_t1(signal, build.INVERSION_MS), t1, rtol=1e-4)


def test_the_reference_map_is_that_of_the_tubes_in_the_cropped_matrix() -> None:
    n = 2 * SIZE
    row, col = np.meshgrid(*[np.arange(n) - SIZE] * 2, indexing="ij")
    left, right = ((row / 20) ** 2 + ((col - c) / 20) ** 2 < 1 for c in (-40, 40))
    t1 = np.where(left, 400.0, 1200.0)
    decay = np.exp(-build.INVERSION_MS[:, None, None] / t1)
    images = (left | right) * (1 - 1.7 * decay)
    wide = np.zeros((len(decay), 4, n, 2 * n), complex)
    wide[..., n // 2 : -n // 2] = images[:, None] * _coils(n, 4)
    at = np.zeros((2, SIZE, SIZE), bool)
    at[0, 45:51, 25:31] = at[1, 45:51, 65:71] = True
    kspace = fft2c(torch.from_numpy(wide).to(torch.complex64))
    found = build.tube_t1(kspace, at.any(0))
    assert np.allclose(found[at[0]], 400, rtol=0.01) and np.allclose(found[at[1]], 1200, rtol=0.01)
    assert not found[~at.any(0)].any()


def test_spokes_become_frames_that_agree_with_the_image_they_sample() -> None:
    row, col = np.meshgrid(*[np.linspace(-1, 1, SIZE)] * 2, indexing="ij")
    smooth = np.exp(-6 * (row**2 + (col - 0.1) ** 2))
    images = torch.from_numpy(smooth * _coils(SIZE, COILS)).to(torch.complex64)
    samples, spokes = 256, 400
    angle = torch.arange(spokes, dtype=torch.float64) * build.ANGLE
    # Half a grid step apart, as the file's oversampled readout.
    radius = (torch.arange(samples) - samples // 2) / 2 * 2 * np.pi / SIZE
    inside = radius.abs() < np.pi
    where = torch.stack([angle.sin(), angle.cos()])[..., None] * radius[inside]
    kspace = torch.zeros(COILS, spokes, samples, dtype=torch.complex64)
    lines = nufft.forward(nufft.DEFAULT, images[None], where.flatten(1).float())[0]
    kspace[..., inside] = lines.reshape(COILS, spokes, -1)

    out = build.gridded_frames(kspace, 40)
    assert out["kspace"].shape == (10, COILS, SIZE, SIZE) and out["mask"].shape == (10, SIZE, SIZE)
    assert 0.2 < out["mask"].mean() < 0.6
    assert not out["kspace"].abs().sum(1)[out["mask"] == 0].any()
    # Together the frames cover the grid: their mean is the object's k-space.
    mean = out["kspace"].sum(0) / out["mask"].sum(0).clamp_min(1)
    rss = ifft2c(mean).abs().square().sum(0).sqrt()
    truth = images.abs().square().sum(0).sqrt()
    scale = (rss * truth).sum() / truth.square().sum()
    assert (rss - scale * truth).norm() / (scale * truth).norm() < 0.05
