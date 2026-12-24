"""Tests for ``spectramr.models.layers.kan.fastkanconv``."""

from __future__ import annotations

import torch

from spectramr.models.layers.kan.fastkanconv import FastKANConvLayer, SplineConv2D


def test_standalone_spline_conv_is_initialised() -> None:
    """PLANTED: an empty ``reset_parameters`` left the weight as uninitialised memory."""
    first = SplineConv2D(4, 8, kernel_size=3, init_scale=0.1)
    second = SplineConv2D(4, 8, kernel_size=3, init_scale=0.1)
    assert torch.equal(first.weight, second.weight)
    assert 0.05 < float(first.weight.detach().std()) < 0.15
    assert float(first.weight.detach().abs().max()) <= 2.0
    assert torch.count_nonzero(first.bias) == 0


def test_spline_conv_leaves_the_global_stream_untouched() -> None:
    """A draw from the global generator would shift every layer built afterwards."""
    torch.manual_seed(7)
    expected = torch.rand(3)
    torch.manual_seed(7)
    SplineConv2D(4, 8, kernel_size=3)
    assert torch.equal(torch.rand(3), expected)


def test_parent_layer_still_owns_the_spline_weight() -> None:
    torch.manual_seed(0)
    layer = FastKANConvLayer(4, 8, kernel_size=3)
    standalone = SplineConv2D(*layer.spline_conv.weight.shape[1::-1], kernel_size=3)
    assert layer.spline_conv.weight.shape != standalone.weight.shape or not torch.equal(
        layer.spline_conv.weight, standalone.weight
    )


def test_fastkan_layer_forward_takes_only_the_input() -> None:
    import inspect

    import torch

    from spectramr.models.layers.kan.kan_convs.kans.layers import FastKANLayer

    layer = FastKANLayer(4, 3)
    assert list(inspect.signature(layer.forward).parameters) == ["x"]
    assert layer(torch.randn(5, 4)).shape == (5, 3)


def test_a_depth_last_volume_is_convolved_slice_by_slice() -> None:
    torch.manual_seed(0)
    layer = FastKANConvLayer(2, 3, kernel_size=3, padding=1).eval()
    x = torch.randn(2, 2, 6, 4, 3)
    with torch.no_grad():
        out = layer(x)
        per_slice = torch.stack([layer(x[..., d]) for d in range(3)], dim=-1)
    assert out.shape == (2, 3, 6, 4, 3)
    torch.testing.assert_close(out, per_slice)


def test_a_depth_second_single_slice_keeps_its_layout() -> None:
    layer = FastKANConvLayer(2, 3, kernel_size=3, padding=1).eval()
    x = torch.randn(2, 2, 1, 6, 4)
    with torch.no_grad():
        out = layer(x)
        flat = layer(x.squeeze(2))
    assert out.shape == (2, 3, 1, 6, 4)
    torch.testing.assert_close(out.squeeze(2), flat)
