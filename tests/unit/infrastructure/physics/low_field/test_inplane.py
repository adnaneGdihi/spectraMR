"""Slices of any scanner with a protocol's voxels, blur and noise, against closed forms."""

import math

import pytest
import torch

from spectramr.infrastructure.physics.low_field.inplane import scanner_grid, show_on_scanner
from spectramr.infrastructure.physics.low_field.noise import white_noise
from spectramr.infrastructure.physics.low_field.protocols import low_field_protocol

HYPERFINE, OSI2 = low_field_protocol("hyperfine_rc8_axial"), low_field_protocol("osi2one_47mt_tse")
MM = (0.9375, 0.9375)


def _shown(images, protocol=HYPERFINE, contrast="T1w", seed=1, **options):
    b, s = images.shape[:2]
    shape = (s, *scanner_grid(protocol, images.shape[2:], MM))
    white = torch.stack([white_noise(shape, seed + i, torch.device("cpu")) for i in range(b)])
    return show_on_scanner(images, protocol, contrast, MM, white, **options)


def _disc(value=1.0, radius=70):
    y, x = torch.meshgrid(torch.arange(256.0) - 128, torch.arange(256.0) - 128, indexing="ij")
    return torch.where(y.square() + x.square() < radius**2, value, 0.0).expand(1, 6, 256, 256)


def test_the_grid_has_the_protocols_voxels_over_the_same_field_of_view():
    assert scanner_grid(HYPERFINE, (256, 256), MM) == (150, 150)
    with pytest.raises(ValueError, match="coarser than"):
        scanner_grid(HYPERFINE, (128, 128), (2.0, 1.0))


def test_a_bar_pattern_loses_what_the_coarser_voxels_and_the_blur_leave_out():
    """The contrast of a sine is the product of the Hamming window and the Gaussian at its frequency."""
    cycles = 32
    x = torch.arange(256.0)
    image = (1.0 + 0.5 * torch.cos(2 * math.pi * cycles * x / 256)).expand(1, 1, 256, 256)
    out = _shown(image, noise_scale=0.0)[0, 0, 128]
    spectrum = torch.fft.rfft(out)  # a 1-D line profile, no k-space convention involved
    amplitude = 2 * float(spectrum[cycles].abs() / spectrum[0].abs())
    fwhm = HYPERFINE.contrast("T1w").blur_mm / (256 * MM[1] / 150)
    f = cycles / 150
    gauss = math.exp(-2 * (math.pi * fwhm / 2.35482 * f) ** 2)
    window = 1 - 0.6 * (0.46 - 0.46 * math.cos(2 * math.pi * f))
    linear = (math.sin(math.pi * f) / (math.pi * f)) ** 2  # the bilinear step back
    assert amplitude == pytest.approx(0.5 * gauss * window * linear, rel=0.06)


@pytest.mark.parametrize("protocol", [HYPERFINE, OSI2])
def test_the_noise_has_the_variance_of_the_protocol(protocol):
    """Complex noise of variance v on a level of 1 leaves a magnitude of variance about v."""
    image = _disc(100.0)
    quiet, noisy = _shown(image, protocol, noise_scale=0.0), _shown(image, protocol)
    inside = (slice(None), slice(None), slice(100, 156), slice(100, 156))
    # Averaging over the bilinear step lowers a white variance by at most (2/3)^2.
    share = float((noisy - quiet)[inside].var()) / 100.0**2
    variance = protocol.contrast("T1w").noise.variance
    assert 0.4 * variance < share < 1.1 * variance


def test_items_and_scales_are_independent():
    pair = torch.cat([_disc(1.0), _disc(50.0, 60)])
    both = _shown(pair)
    assert torch.allclose(both[1:], _shown(pair[1:], seed=2), rtol=1e-4, atol=1e-4)
    assert torch.allclose(_shown(7.0 * pair) / 7.0, both, rtol=1e-4, atol=1e-3)


def test_an_empty_slice_stays_finite():
    assert bool(_shown(torch.zeros(1, 1, 64, 64)).isfinite().all())
