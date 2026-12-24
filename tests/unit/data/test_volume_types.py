import pytest
import torch

from spectramr.config.schemas.enums import ComplexLayout, VolumeDomain
from spectramr.data import volume_types as t


def _z():
    return torch.complex(torch.randn(2, 3, 4, 5), torch.randn(2, 3, 4, 5))


@pytest.mark.parametrize("layout", list(ComplexLayout))
def test_every_layout_round_trips_through_native(layout):
    z = _z()
    packed = t.convert_layout(z, ComplexLayout.NATIVE, layout)
    assert torch.equal(t.convert_layout(packed, layout, ComplexLayout.NATIVE), z)


def test_layout_shapes():
    z = _z()
    assert tuple(t.complex_to_interleaved(z).shape) == (2, 3, 4, 5, 2)
    assert tuple(t.complex_to_channel_stacked(z).shape) == (2, 6, 4, 5)
    re, im = t.complex_to_split(z)
    assert torch.equal(re, z.real) and torch.equal(im, z.imag)


def test_channel_stacked_puts_real_then_imag_per_channel():
    z = _z()
    s = t.complex_to_channel_stacked(z)
    assert torch.equal(s[:, 0], z.real[:, 0]) and torch.equal(s[:, 1], z.imag[:, 0])


@pytest.mark.parametrize(
    "call",
    [
        lambda: t.complex_to_interleaved(torch.zeros(2, 2)),
        lambda: t.interleaved_to_complex(torch.zeros(2, 3)),
        lambda: t.channel_stacked_to_complex(torch.zeros(3, 4, 4)),
        lambda: t.channel_stacked_to_complex(torch.zeros(4, 4)),
        lambda: t.split_to_complex(torch.zeros(2), torch.zeros(3)),
        lambda: t.interleaved_to_complex(torch.zeros(2, 2, dtype=torch.float16)),
        lambda: t.convert_layout(torch.zeros(2, 2), "native", "interleaved"),
        lambda: t.convert_layout(_z(), "native", "planar"),
    ],
)
def test_unsupported_layout_or_dtype_raises(call):
    with pytest.raises(ValueError):
        call()


def test_domain_tags():
    z = _z()
    assert t.domain_of(z) is VolumeDomain.KSPACE and t.domain_of(z.real) is VolumeDomain.IMAGE
    real = z.real
    assert t.as_kspace(z) is z and t.as_image(real) is real
    with pytest.raises(ValueError):
        t.as_kspace(z.real)


def test_protocols_and_reused_aliases():
    from spectramr.core import types as core

    assert t.KSpace is core.KSpace and t.Mask is core.Mask
    assert isinstance({"a": 1}, t.Sample) and isinstance((0,) * 6, t.PatchLocation)


def _stack_reference(x):
    """The two-op body the one-copy encoder replaced; kept as the parity definition."""
    return torch.stack([x.real, x.imag], dim=-3).flatten(-4, -3)


def _complex(shape, dtype):
    real = torch.randn(*shape, dtype=torch.float64)
    return torch.complex(real, torch.randn_like(real)).to(dtype)


_STACK_CASES = {
    "chw": lambda d: _complex((4, 6, 5), d),
    "schw": lambda d: _complex((3, 4, 6, 5), d),
    "single_coil": lambda d: _complex((3, 1, 6, 5), d),
    "permuted": lambda d: _complex((6, 5, 3, 4), d).permute(2, 3, 0, 1),
    "strided": lambda d: _complex((3, 8, 6, 10), d)[:, ::2, :, ::2],
    "zero_size": lambda d: _complex((0, 4, 6, 5), d),
    "zero_channels": lambda d: _complex((3, 0, 6, 5), d),
}


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("case", sorted(_STACK_CASES))
def test_channel_stacked_is_bit_identical_to_the_stack_reference(case, dtype):
    z = _STACK_CASES[case](dtype)
    ref, out = _stack_reference(z), t.complex_to_channel_stacked(z)
    assert torch.equal(out, ref)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    assert out.is_contiguous() and ref.is_contiguous()


@pytest.mark.parametrize("case", sorted(_STACK_CASES))
def test_channel_stacked_never_aliases_its_input(case):
    z = _STACK_CASES[case](torch.complex64)
    before = z.clone()
    out = t.complex_to_channel_stacked(z)
    if out.numel():
        assert out.untyped_storage().data_ptr() != z.untyped_storage().data_ptr()
    out.fill_(7.0)
    assert torch.equal(z, before)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("shape", [(4, 6, 5, 1), (4, 6, 5, 3), (1, 6, 5, 3), (4, 6, 5, 0)])
def test_channel_stacked_on_a_leading_channel_axis_matches_the_permuted_reference(shape, dtype):
    z = _complex(shape, dtype)
    ref = _stack_reference(z.permute(3, 0, 1, 2)).permute(1, 2, 3, 0).contiguous()
    out = t.complex_to_channel_stacked(z, dim=0)
    assert torch.equal(out, ref) and out.dtype == ref.dtype and out.is_contiguous()
    before = z.clone()
    out.fill_(7.0)
    assert torch.equal(z, before)


@pytest.mark.parametrize("dim", [2, -2, 4, -5])
def test_channel_stacked_rejects_a_spatial_or_missing_channel_axis(dim):
    with pytest.raises(ValueError):
        t.complex_to_channel_stacked(_complex((2, 3, 4, 5), torch.complex64), dim=dim)
