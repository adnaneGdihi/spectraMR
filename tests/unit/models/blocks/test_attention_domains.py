"""Tests for the feature-domain SSOT (models/blocks/attention_domains.py)."""

import pytest
import torch

from spectramr.models.blocks.attention_domains import (
    complex_to_interleaved,
    interleaved_to_complex,
    validate_feature_domain,
)

pytestmark = pytest.mark.unit


class TestValidateFeatureDomain:
    def test_accepts_both_valid_values(self):
        assert validate_feature_domain("kspace") == "kspace"
        assert validate_feature_domain("image") == "image"

    def test_normalises_case(self):
        assert validate_feature_domain("KSPACE") == "kspace"
        assert validate_feature_domain("Image") == "image"

    def test_raises_on_unknown(self):
        with pytest.raises(ValueError, match="feature_domain"):
            validate_feature_domain("frequency")

    def test_raises_on_none_string(self):
        with pytest.raises(ValueError, match="feature_domain"):
            validate_feature_domain("none")


class TestLayoutHelpers:
    def test_roundtrip(self):
        x = torch.randn(2, 8, 16, 16)
        assert torch.equal(complex_to_interleaved(interleaved_to_complex(x)), x)

    def test_complex_roundtrip(self):
        h = torch.complex(torch.randn(2, 4, 16, 16), torch.randn(2, 4, 16, 16))
        assert torch.equal(interleaved_to_complex(complex_to_interleaved(h)), h)

    def test_interleaving_order(self):
        """x[:, 0::2] is real, x[:, 1::2] is imag."""
        x = torch.zeros(1, 4, 2, 2)
        x[:, 0] = 1.0  # real of complex-ch 0
        x[:, 1] = 2.0  # imag of complex-ch 0
        x[:, 2] = 3.0  # real of complex-ch 1
        x[:, 3] = 4.0  # imag of complex-ch 1
        h = interleaved_to_complex(x)
        assert torch.equal(h[:, 0].real, torch.full((1, 2, 2), 1.0))
        assert torch.equal(h[:, 0].imag, torch.full((1, 2, 2), 2.0))
        assert torch.equal(h[:, 1].real, torch.full((1, 2, 2), 3.0))
        assert torch.equal(h[:, 1].imag, torch.full((1, 2, 2), 4.0))

    def test_odd_channels_raise(self):
        with pytest.raises(ValueError, match="even channels"):
            interleaved_to_complex(torch.randn(1, 3, 4, 4))


def test_layout_converters_equal_the_strided_forms_with_gradients() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 8, 3, 5, dtype=torch.double, requires_grad=True)
    got, want = interleaved_to_complex(x), torch.complex(x[:, 0::2], x[:, 1::2])
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    g = torch.randn_like(got)
    torch.testing.assert_close(
        torch.autograd.grad(got, x, g)[0], torch.autograd.grad(want, x, g)[0], rtol=0, atol=0
    )
    z = torch.randn(2, 4, 3, 5, dtype=torch.cdouble, requires_grad=True)
    got, want = complex_to_interleaved(z), torch.stack([z.real, z.imag], dim=2).flatten(1, 2)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    g = torch.randn_like(got)
    torch.testing.assert_close(
        torch.autograd.grad(got, z, g)[0], torch.autograd.grad(want, z, g)[0], rtol=0, atol=0
    )


@pytest.mark.parametrize("channels", [1, 3])
def test_complex_to_interleaved_returns_a_fresh_contiguous_tensor(channels) -> None:
    """C = 1 used to come back as a strided view of the input; a conj view used to raise."""
    z = torch.randn(2, channels, 4, 4, dtype=torch.cfloat)
    out = complex_to_interleaved(z)
    assert out.is_contiguous()
    out.mul_(0)
    assert z.abs().sum() > 0
    torch.testing.assert_close(
        complex_to_interleaved(z.conj()), torch.stack([z.real, -z.imag], dim=2).flatten(1, 2)
    )
