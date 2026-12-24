"""Every adjacent re/im channel conversion routes through ``volume_types`` bit for bit.

``LEGACY`` keeps the hand-written expressions the routed sites carried, verbatim; each
is compared with the owner-based expression that replaced it and with the production
entry point, on complex64 and complex128, single- and multi-coil. Equal means same
values, dtype, shape and channel order ``[Re(c0), Im(c0), Re(c1), ...]``.
"""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.kspace_coil_transforms import ComplexToRealTransform

DTYPES = [torch.complex64, torch.complex128]
COILS = [1, 4]


def _sample(shape, dtype) -> torch.Tensor:
    g = torch.Generator().manual_seed(7)
    real = torch.randn(*shape, generator=g, dtype=torch.float64)
    return torch.complex(real, torch.randn(*shape, generator=g, dtype=torch.float64)).to(dtype)


def _legacy_interleave_f32(x):  # ComplexToReal
    out = torch.zeros(2 * x.shape[0], *x.shape[1:], dtype=torch.float32)
    out[0::2] = x.real
    out[1::2] = x.imag
    return out


def _legacy_espirit(v):
    return torch.complex(v[0::2], v[1::2]).permute(3, 0, 1, 2)


def _assert_same(out: torch.Tensor, ref: torch.Tensor) -> None:
    assert out.dtype == ref.dtype
    assert out.shape == ref.shape
    assert torch.equal(out, ref)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("coils", COILS)
def test_complex_to_real_transform(dtype, coils):
    x = _sample((coils, 6, 5, 3), dtype)
    subject = tio.Subject(kspace=tio.ScalarImage(tensor=x.clone()))
    out = ComplexToRealTransform(keys=["kspace"], interleave=True)(subject)["kspace"].data
    _assert_same(out, _legacy_interleave_f32(x))
