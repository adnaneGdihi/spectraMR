"""P7: complex to stacked-real, the two registered adapters against the owner in ``volume_types``.

The adapters (``ComplexToRealImagInterleave``, ``KSpaceToRealImagInterleave``) share one body and
force float32; the owner (``complex_to_channel_stacked``) keeps the input precision and takes a
``dim``. A merge must change exactly the DISAGREE tests.
"""

from __future__ import annotations

import pytest
import torch

import spectramr.data.adapters  # noqa: F401  triggers @register_adapter
from spectramr.data.adapters.channels import ComplexToRealImagInterleave
from spectramr.data.adapters.fourier import KSpaceToRealImagInterleave
from spectramr.data.volume_types import complex_to_channel_stacked, complex_to_interleaved

_ADAPTERS = [ComplexToRealImagInterleave, KSpaceToRealImagInterleave]


def _complex(dtype: torch.dtype, shape: tuple[int, ...] = (2, 3, 4, 5)) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    real = torch.randn(shape, generator=g, dtype=dtype)
    imag = torch.randn(shape, generator=g, dtype=dtype)
    return torch.complex(real, imag)


def test_p7_the_two_adapters_agree_with_each_other_at_both_precisions() -> None:
    for dtype in (torch.float32, torch.float64):
        x = _complex(dtype)
        assert torch.equal(ComplexToRealImagInterleave()(x), KSpaceToRealImagInterleave()(x))


def test_p7_the_two_adapters_raise_on_real_input_with_different_messages() -> None:
    real = torch.zeros(1, 2, 3, 3)
    with pytest.raises(ValueError, match="complex_to_real_imag_interleave expects a complex"):
        ComplexToRealImagInterleave()(real)
    with pytest.raises(ValueError, match="kspace_to_real_imag_interleave expects a complex"):
        KSpaceToRealImagInterleave()(real)


@pytest.mark.parametrize("adapter", _ADAPTERS)
def test_p7_adapter_layout_is_even_real_odd_imag_on_axis_one(adapter: type) -> None:
    x = _complex(torch.float32)
    out = adapter()(x)
    assert tuple(out.shape) == (2, 6, 4, 5)
    assert torch.equal(out[:, 0::2], x.real) and torch.equal(out[:, 1::2], x.imag)


def test_p7_agree_at_complex64_adapters_equal_the_owner_bit_for_bit() -> None:
    x = _complex(torch.float32)
    assert torch.equal(ComplexToRealImagInterleave()(x), complex_to_channel_stacked(x))


@pytest.mark.parametrize("adapter", _ADAPTERS)
def test_p7_disagree_complex128_adapters_narrow_to_float32_the_owner_keeps_float64(
    adapter: type,
) -> None:
    x = _complex(torch.float64)
    out, owner = adapter()(x), complex_to_channel_stacked(x)
    assert out.dtype == torch.float32 and owner.dtype == torch.float64
    assert not torch.equal(out.double(), owner)
    assert 0.0 < (out.double() - owner).abs().max().item() < 1e-6
    assert torch.equal(out, owner.float())


def test_p7_disagree_default_axis_on_5d_adapters_stack_axis1_owner_axis_minus3() -> None:
    x = _complex(torch.float32, (2, 3, 4, 5, 6))
    assert tuple(ComplexToRealImagInterleave()(x).shape) == (2, 6, 4, 5, 6)
    assert tuple(complex_to_channel_stacked(x).shape) == (2, 3, 8, 5, 6)
    assert torch.equal(
        ComplexToRealImagInterleave()(x), complex_to_channel_stacked(x, dim=1)
    )


def test_p7_disagree_two_axis_input_adapters_accept_it_owner_raises() -> None:
    x = torch.zeros(2, 3, dtype=torch.complex64)
    assert tuple(ComplexToRealImagInterleave()(x).shape) == (2, 6)
    with pytest.raises(ValueError, match="channel-stacked layout needs"):
        complex_to_channel_stacked(x)


def test_p7_disagree_one_axis_input_adapters_fail_on_an_unpack_not_a_named_error() -> None:
    with pytest.raises(ValueError, match="not enough values to unpack"):
        ComplexToRealImagInterleave()(torch.zeros(3, dtype=torch.complex64))


def test_p7_owner_real_input_message_names_the_dtype() -> None:
    real = torch.zeros(1, 2, 3, 3)
    with pytest.raises(ValueError, match=r"expected a complex tensor, got torch\.float32"):
        complex_to_channel_stacked(real)


def test_p7_interleaved_is_a_trailing_2_axis_in_the_owner_and_a_2c_axis_in_the_adapters() -> None:
    x = _complex(torch.float32)
    assert tuple(complex_to_interleaved(x).shape) == (2, 3, 4, 5, 2)
    assert tuple(ComplexToRealImagInterleave()(x).shape) == (2, 6, 4, 5)
