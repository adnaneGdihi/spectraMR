"""One line-undersampling helper: exact k-space lines, unchanged layout, shared by LOUPE and BALD."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.strategies.line_undersampling import undersample_lines
from spectramr.infrastructure.training.strategies.loupe_strategy import LOUPEStrategy

H, W = 16, 24


def _lines() -> torch.Tensor:
    mask = torch.zeros(W, dtype=torch.bool)
    mask[[2, 7, 11, 12, 13, 20]] = True
    return mask


def test_interleaved_and_complex_inputs_keep_layout_and_only_the_given_lines() -> None:
    torch.manual_seed(0)
    image = torch.randn(2, 4, H, W, dtype=torch.complex64)
    interleaved = torch.view_as_real(image).permute(0, 1, 4, 2, 3).reshape(2, 8, H, W)
    expected = ifft2c(fft2c(image) * _lines())
    out = undersample_lines(image, _lines())
    assert torch.equal(out, expected)
    real = undersample_lines(interleaved, _lines())
    assert real.shape == interleaved.shape and real.dtype == interleaved.dtype
    torch.testing.assert_close(torch.complex(real[:, 0::2], real[:, 1::2]), expected)
    energy = fft2c(out).abs().amax(dim=(0, 1, 2))
    assert torch.equal(energy > 1e-4, _lines())


def test_a_magnitude_input_returns_the_zero_filled_magnitude() -> None:
    image = torch.rand(2, 1, H, W)
    expected = ifft2c(fft2c(image.to(torch.complex64)) * _lines()).abs()
    torch.testing.assert_close(undersample_lines(image, _lines()), expected)


@pytest.mark.parametrize(
    ("channels", "dtype"), [(8, torch.float32), (1, torch.float32), (4, torch.complex64)]
)
def test_loupe_applies_exactly_this_helper(channels: int, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    image, line = torch.randn(2, channels, H, W, dtype=dtype), torch.rand(W)
    loupe = object.__new__(LOUPEStrategy)
    assert torch.equal(loupe._apply_learned_mask(image, line), undersample_lines(image, line))
