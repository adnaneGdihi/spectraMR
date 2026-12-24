"""Algebraic invariants of the centred, orthonormal k-space transform (rule 2's owner)."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

pytestmark = pytest.mark.property

ATOL = 1e-4
RTOL = 1e-4
_SETTINGS = settings(max_examples=25, deadline=None)


@st.composite
def complex_images(draw: st.DrawFn) -> torch.Tensor:
    """A complex ``[B, C, H, W]`` tensor; odd and even sides, non-square included."""
    b = draw(st.integers(1, 2))
    c = draw(st.integers(1, 3))
    h = draw(st.integers(2, 17))
    w = draw(st.integers(2, 17))
    seed = draw(st.integers(0, 2**31 - 1))
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(b, c, h, w, dtype=torch.complex64, generator=gen)


@_SETTINGS
@given(
    x=complex_images(),
    a=st.complex_numbers(max_magnitude=10.0, allow_nan=False, allow_infinity=False),
)
def test_fft2c_is_linear(x: torch.Tensor, a: complex) -> None:
    y = torch.randn_like(x)
    assert torch.allclose(fft2c(a * x + y), a * fft2c(x) + fft2c(y), atol=ATOL * 10, rtol=RTOL)


@_SETTINGS
@given(x=complex_images())
def test_fft2c_preserves_energy(x: torch.Tensor) -> None:
    """Orthonormal: Parseval holds with no 1/N factor."""
    energy_image = x.abs().pow(2).sum()
    energy_kspace = fft2c(x).abs().pow(2).sum()
    assert torch.isclose(energy_image, energy_kspace, rtol=1e-4)


@_SETTINGS
@given(x=complex_images())
def test_ifft2c_inverts_fft2c(x: torch.Tensor) -> None:
    assert torch.allclose(ifft2c(fft2c(x)), x, atol=ATOL, rtol=RTOL)
    assert torch.allclose(fft2c(ifft2c(x)), x, atol=ATOL, rtol=RTOL)
