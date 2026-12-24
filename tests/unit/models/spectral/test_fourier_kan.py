"""FourierKANLayer: the single-GEMM forward against the explicit contraction."""

import math

import torch

from spectramr.models.spectral.fourier_kan import FourierKANLayer


def _reference(layer: FourierKANLayer, x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1, layer.in_features)
    k = torch.arange(1, layer.grid_size + 1).float().view(1, 1, -1)
    angles = flat.unsqueeze(-1) * k * math.pi
    basis = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    out = layer.base_linear(flat) + torch.einsum("nib,oib->no", basis, layer.fourier_coeffs)
    return out.view(*x.shape[:-1], layer.out_features)


def test_forward_matches_the_explicit_contraction() -> None:
    torch.manual_seed(0)
    layer = FourierKANLayer(6, 4, grid_size=3)
    x = torch.randn(2, 5, 6)
    torch.testing.assert_close(layer(x), _reference(layer, x), rtol=1e-4, atol=1e-5)


def test_a_non_contiguous_input_is_accepted() -> None:
    layer = FourierKANLayer(6, 4)
    x = torch.randn(2, 6, 5).transpose(1, 2)
    assert not x.is_contiguous()
    assert layer(x).shape == (2, 5, 4)


def test_the_frequency_buffer_stays_out_of_the_state_dict() -> None:
    assert set(FourierKANLayer(3, 2).state_dict()) == {
        "fourier_coeffs",
        "base_linear.weight",
        "base_linear.bias",
    }
