"""The functions every retired ``FFTTransformer`` method was repointed to.

``FFTTransformer`` was a device-moving wrapper: each method delegated to one
``fft_ops`` function, measured equal at 0.0 before the class was deleted. This
file pins what those functions compute on the inputs the class saw -- complex
and real-interleaved, even and odd extents -- so a later change to an owner
cannot hide behind the repoint.
"""

from __future__ import annotations

import pytest
import torch

import spectramr.infrastructure.physics.fft_ops as fft_ops
from spectramr.infrastructure.physics.fft_ops import (
    _to_complex,
    fft2c,
    fft2c_masked,
    fftnc,
    ifft2c,
    ifftnc,
)

SHAPES = [(2, 2, 16, 16), (2, 2, 15, 17), (2, 4, 8, 6), (1, 3, 7, 9)]


def _inputs(shape):
    g = torch.Generator().manual_seed(0)
    real = torch.randn(*shape, generator=g)  # real; even C reads as interleaved real/imag
    cplx = torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))
    return {"real": real, "complex": cplx}


def _textbook(x: torch.Tensor, dims: tuple[int, ...], inverse: bool) -> torch.Tensor:
    f = torch.fft.ifftn if inverse else torch.fft.fftn
    z = torch.fft.ifftshift(x.to(torch.complex64), dim=dims)
    return torch.fft.fftshift(f(z, dim=dims, norm="ortho"), dim=dims)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("kind", ["real", "complex"])
def test_fft2c_pair_is_the_centred_transform_of_the_complex_view(kind, shape) -> None:
    """``fft2c`` / ``ifft2c`` (formerly also ``image_to_kspace`` / ``kspace_to_image``)."""
    x = _inputs(shape)[kind]
    z = _to_complex(x)
    assert torch.allclose(fft2c(x), _textbook(z, (-2, -1), False), atol=1e-5)
    assert torch.allclose(ifft2c(x), _textbook(z, (-2, -1), True), atol=1e-5)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("kind", ["real", "complex"])
def test_fftnc_with_dims_keeps_every_channel(kind, shape) -> None:
    """``fftnc(x, dims=(-2, -1))`` never reinterprets channels, unlike ``fft2c``."""
    x = _inputs(shape)[kind]
    k = fftnc(x, dims=(-2, -1))
    assert k.shape == x.shape
    assert torch.allclose(k, _textbook(x, (-2, -1), False), atol=1e-5)
    assert torch.allclose(ifftnc(k, dims=(-2, -1)), x.to(k.dtype), atol=1e-5)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_fft2c_masked_is_the_masked_fft2c(shape) -> None:
    x = _inputs(shape)["complex"]
    mask = (torch.rand(1, 1, *shape[-2:], generator=torch.Generator().manual_seed(1)) > 0.5).float()
    assert torch.allclose(fft2c_masked(x, mask), fft2c(x) * mask, atol=1e-6)


def test_the_wrapper_class_is_gone() -> None:
    """The class and its factories are retired; the functions are the one owner."""
    assert not hasattr(fft_ops, "FFTTransformer")
    assert "FFTTransformer" not in fft_ops.__all__
