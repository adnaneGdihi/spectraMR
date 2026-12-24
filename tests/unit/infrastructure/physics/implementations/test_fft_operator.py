"""``FFT2DOperator`` and ``MultiCoilFFTOperator`` are the centred ``fft_ops`` transforms.

Until this was pinned they computed ``fftshift(fft2(x))`` and ``ifft2(ifftshift(k))``:
a self-consistent pair that shifted the image origin by half the field of view
against every measurement built with ``fft2c``. The convention gate checks the
centring; this file pins each operator method to its ``fft_ops`` function.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c, sense_adjoint, sense_forward
from spectramr.infrastructure.physics.implementations.fft_operator import (
    FFT2DOperator,
    MultiCoilFFTOperator,
)

SHAPES = [(2, 1, 16, 16), (2, 1, 15, 17)]


def _c(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.complex64)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_single_coil_operator_is_fft2c(shape) -> None:
    torch.manual_seed(0)
    x, op = _c(*shape), FFT2DOperator()
    mask = (torch.rand(1, 1, *shape[-2:]) > 0.5).float()
    assert torch.equal(op.forward(x), fft2c(x))
    assert torch.equal(op.forward(x, mask=mask), fft2c(x) * mask)
    k = fft2c(x)
    assert torch.equal(op.adjoint(k), ifft2c(k))
    assert torch.equal(op.adjoint(k, mask=mask), ifft2c(k * mask))


@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_real_input_keeps_its_channels(shape) -> None:
    """A real ``[B, 2, H, W]`` is two real images, not one interleaved complex one."""
    x = torch.randn(shape[0], 2, *shape[-2:])
    out = FFT2DOperator().forward(x)
    assert out.shape == x.shape
    assert torch.equal(out, fft2c(x.to(torch.complex64)))


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("op_cls", [FFT2DOperator, MultiCoilFFTOperator])
def test_multi_coil_operator_is_sense(op_cls, shape) -> None:
    torch.manual_seed(0)
    x, smaps = _c(*shape), _c(shape[0], 4, *shape[-2:])
    mask = (torch.rand(1, 1, *shape[-2:]) > 0.5).float()
    op = op_cls()
    k = op.forward(x, smaps=smaps, mask=mask)
    assert torch.equal(k, sense_forward(x, smaps, mask))
    assert torch.equal(op.adjoint(k, smaps=smaps, mask=mask), sense_adjoint(k, smaps, mask))
    rss = sense_adjoint(k, smaps, mask, combine_rss=True)
    rss_kw = {"combine_rss": True} if op_cls is FFT2DOperator else {"combine_method": "rss"}
    assert torch.equal(op.adjoint(k, smaps=smaps, mask=mask, **rss_kw), rss)


def test_multi_coil_operator_raises_without_smaps_or_on_unknown_combine() -> None:
    op, k = MultiCoilFFTOperator(), _c(1, 2, 8, 8)
    with pytest.raises(ValueError, match="requires sensitivity maps"):
        op.forward(k, smaps=None)
    with pytest.raises(ValueError, match="Unknown combine_method"):
        op.adjoint(k, smaps=_c(1, 2, 8, 8), combine_method="mean")


@pytest.mark.parametrize("op_cls", [FFT2DOperator, MultiCoilFFTOperator])
@pytest.mark.parametrize("knob", ["center", "normalized"])
def test_retired_knobs_are_refused(op_cls, knob) -> None:
    with pytest.raises(TypeError):
        op_cls(**{knob: True})
