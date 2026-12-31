"""CoilGaugeLayer: equivariance under a unitary coil remix, and planted violations."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.models.blocks.coil_gauge_layers import CoilGaugeLayer
from spectramr.models.layers.complex_conv import ComplexConv2d


def _unitary(coils: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(coils, coils, dtype=dtype))[0]


def _remix(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ce,baehw->bachw", u, v)


def _error(layer: nn.Module, coils: int, dtype: torch.dtype) -> float:
    v = torch.randn(2, 3, coils, 12, 16, dtype=dtype)
    u = _unitary(coils, dtype)
    with torch.no_grad():
        ref = _remix(u, layer(v))
        return float((layer(_remix(u, v)) - ref).norm() / ref.norm())


class _BiasedConv(CoilGaugeLayer):
    """Planted violation: a bias on the complex convolution."""

    def __init__(self, in_fields: int, out_fields: int) -> None:
        super().__init__(in_fields, out_fields)
        self.conv = ComplexConv2d(in_fields, out_fields, 3, padding=1, bias=True)
        nn.init.constant_(self.conv.bias_real, 0.5)
        nn.init.constant_(self.conv.bias_imag, 0.5)


class _PerCoilWeight(CoilGaugeLayer):
    """Planted violation: one weight per coil."""

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        weight = torch.linspace(0.5, 1.5, v.shape[2], dtype=v.real.dtype)
        return super().forward(v * weight[None, None, :, None, None])


@pytest.mark.parametrize("window", [0, 1, 5])
def test_layer_is_equivariant(window: int) -> None:
    torch.manual_seed(0)
    layer = CoilGaugeLayer(3, 3, mixing_window=window).double()
    with torch.no_grad():
        layer.mixing_weights.copy_(torch.tensor([1.0, 0.7, -0.4]))
    assert _error(layer, 5, torch.complex128) <= 1e-10


@pytest.mark.parametrize("cls", [_BiasedConv, _PerCoilWeight])
def test_planted_violation_turns_the_check_red(cls: type[CoilGaugeLayer]) -> None:
    torch.manual_seed(0)
    assert _error(cls(3, 3).double(), 5, torch.complex128) > 1e-2


def test_window_averaging_matches_a_box_filter() -> None:
    layer = CoilGaugeLayer(2, 2, mixing_window=3).double()
    x = torch.randn(1, 2, 3, 6, 7, dtype=torch.complex128)
    r = torch.einsum("bachw,baehw->bcehw", x, x.conj())
    local = r[0, 0, 1].real[1:4, 2:5].mean()
    trace = torch.einsum("bccjk->jk", r[..., 1:4, 2:5]).real.mean()
    assert torch.isclose(layer._coil_matrix(x)[0, 0, 1, 2, 3].real, local / trace)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"in_fields": 0},
        {"out_fields": 1.5},
        {"kernel_size": 4},
        {"kernel_size": 0},
        {"mixing_degree": -1},
        {"mixing_window": 4},
        {"mixing_window": -1},
        {"residual": "yes"},
    ],
)
def test_bad_values_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        CoilGaugeLayer(**{"in_fields": 2, "out_fields": 2, **kwargs})
