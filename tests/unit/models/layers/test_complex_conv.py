"""The interleaved fast path of the complex convolutions equals the stacked block formula."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from spectramr.models.layers.complex_conv import (
    ComplexConv2d,
    ComplexConvTranspose2d,
    _interleaved_bias,
    _interleaved_block,
)


def _deinterleave(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x[:, 0::2], x[:, 1::2]], dim=1)


def _interleave(out: torch.Tensor) -> torch.Tensor:
    c = out.shape[1] // 2
    return torch.stack([out[:, :c], out[:, c:]], dim=2).flatten(1, 2)


def _reference_conv(m: ComplexConv2d, x: torch.Tensor) -> torch.Tensor:
    return m._stacked_conv(m._pad(_deinterleave(x)), None)


def _reference_transpose(m: ComplexConvTranspose2d, x: torch.Tensor) -> torch.Tensor:
    w = torch.cat(
        [
            torch.cat([m.weight_real, m.weight_imag], dim=1),
            torch.cat([-m.weight_imag, m.weight_real], dim=1),
        ],
        dim=0,
    )
    b = None if m.bias_real is None else torch.cat([m.bias_real, m.bias_imag])
    out = F.conv_transpose2d(
        _deinterleave(x), w, b, m.stride, m.padding, m.output_padding, 1, m.dilation
    )
    return _interleave(out)


def _grads(out: torch.Tensor, x: torch.Tensor, m: torch.nn.Module) -> list[torch.Tensor]:
    return torch.autograd.grad(out.square().sum(), [x, *m.parameters()])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kernel_size": 3, "padding": 1},
        {"kernel_size": 1, "bias": False},
        {"kernel_size": 3, "padding": 2, "dilation": 2, "stride": 2},
        {"kernel_size": 3, "padding": 1, "padding_mode": "reflect"},
        {"kernel_size": 3, "padding": 1, "padding_mode": "circular"},
    ],
)
def test_interleaved_conv_matches_the_stacked_block_with_gradients(kwargs) -> None:
    torch.manual_seed(0)
    m = ComplexConv2d(3, 5, **kwargs).double()
    x = torch.randn(2, 6, 11, 11, dtype=torch.double, requires_grad=True)
    fast, ref = m(x), _reference_conv(m, x)
    torch.testing.assert_close(fast, ref, rtol=0, atol=1e-12)
    for a, b in zip(_grads(fast, x, m), _grads(ref, x, m), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kernel_size": 2, "stride": 2},
        {"kernel_size": 3, "stride": 2, "padding": 1, "output_padding": 1},
        {"kernel_size": 1, "bias": False},
    ],
)
def test_interleaved_transpose_matches_the_stacked_block_with_gradients(kwargs) -> None:
    torch.manual_seed(0)
    m = ComplexConvTranspose2d(4, 3, **kwargs).double()
    x = torch.randn(2, 8, 7, 7, dtype=torch.double, requires_grad=True)
    fast, ref = m(x), _reference_transpose(m, x)
    torch.testing.assert_close(fast, ref, rtol=0, atol=1e-12)
    for a, b in zip(_grads(fast, x, m), _grads(ref, x, m), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)


def test_the_interleaved_path_launches_one_conv_and_no_slice_or_cat() -> None:
    m = ComplexConv2d(4, 4, 3, padding=1)
    x = torch.randn(1, 8, 8, 8, requires_grad=True)
    with torch.profiler.profile() as prof:
        m(x).sum().backward()
    names = {e.key for e in prof.key_averages()}
    assert "aten::slice_backward" not in names
    assert sum(e.count for e in prof.key_averages() if e.key == "aten::convolution") == 1


def _as_complex(t: torch.Tensor) -> torch.Tensor:
    return torch.complex(t[:, 0::2], t[:, 1::2])


@pytest.mark.parametrize("groups", [2, 4])
def test_grouped_conv_is_a_true_complex_grouped_conv(groups) -> None:
    """Each group convolves whole complex channels (the stacked layout paired real channels)."""
    torch.manual_seed(0)
    m = ComplexConv2d(4, 4, 3, padding=1, groups=groups).double()
    x = torch.randn(2, 8, 6, 6, dtype=torch.double)
    w = torch.complex(m.weight_real, m.weight_imag)
    b = torch.complex(m.bias_real, m.bias_imag)
    want = F.conv2d(_as_complex(x), w, b, 1, 1, 1, groups)
    torch.testing.assert_close(_as_complex(m(x)), want, rtol=0, atol=1e-12)
    z = _as_complex(x)
    torch.testing.assert_close(_as_complex(m(z)), want, rtol=0, atol=1e-12)
    out_r, out_i = m(z.real.contiguous(), z.imag.contiguous())
    torch.testing.assert_close(torch.complex(out_r, out_i), want, rtol=0, atol=1e-12)


def test_grouped_transpose_is_a_true_complex_grouped_transpose() -> None:
    torch.manual_seed(0)
    m = ComplexConvTranspose2d(4, 6, 2, stride=2, groups=2).double()
    x = torch.randn(2, 8, 5, 5, dtype=torch.double)
    w = torch.complex(m.weight_real, m.weight_imag)
    b = torch.complex(m.bias_real, m.bias_imag)
    want = F.conv_transpose2d(_as_complex(x), w, b, 2, 0, 0, 2)
    torch.testing.assert_close(_as_complex(m(x)), want, rtol=0, atol=1e-12)


def test_complex_and_split_inputs_are_unchanged() -> None:
    torch.manual_seed(0)
    m = ComplexConv2d(3, 2, 3, padding=1).double()
    xr, xi = torch.randn(2, 1, 3, 9, 9, dtype=torch.double).unbind(0)
    out_r, out_i = m(xr, xi)
    interleaved = torch.stack([xr, xi], dim=2).flatten(1, 2)
    torch.testing.assert_close(torch.stack([out_r, out_i], 2).flatten(1, 2), m(interleaved))
    torch.testing.assert_close(m(torch.complex(xr, xi)), m(interleaved))


def test_parameters_and_state_dict_keys_do_not_change() -> None:
    m = ComplexConv2d(2, 2, 3, padding=1)
    assert sorted(m.state_dict()) == ["bias_imag", "bias_real", "weight_imag", "weight_real"]


def test_circular_padding_matches_f_pad() -> None:
    """The circular mode goes through circular_pad2d; values and gradients equal F.pad."""
    torch.manual_seed(0)
    m = ComplexConv2d(3, 4, 3, padding=1, padding_mode="circular").double()
    x = torch.randn(2, 6, 7, 5, dtype=torch.double, requires_grad=True)
    got = m(x)
    w = _interleaved_block(m.weight_real, m.weight_imag, transpose=False)
    b = _interleaved_bias(m.bias_real, m.bias_imag)
    want = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), w, b)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
    g = torch.randn_like(got)
    torch.testing.assert_close(
        torch.autograd.grad(got, x, g)[0], torch.autograd.grad(want, x, g)[0], rtol=0, atol=1e-12
    )


def test_pre_5060_grouped_state_dict_is_refused_and_ungrouped_still_loads() -> None:
    grouped = ComplexConv2d(4, 4, 3, groups=2)
    old = {k: v for k, v in grouped.state_dict().items() if k != "grouped_layout_version"}
    with pytest.raises(RuntimeError, match="#5060"):
        ComplexConv2d(4, 4, 3, groups=2).load_state_dict(old, strict=False)
    grouped.load_state_dict(grouped.state_dict())
    plain = ComplexConv2d(4, 4, 3)
    assert "grouped_layout_version" not in plain.state_dict()
    plain.load_state_dict(plain.state_dict())


@pytest.mark.parametrize("cls", [ComplexConv2d, ComplexConvTranspose2d])
def test_fixed_weights_scope_assembles_each_block_once(cls, monkeypatch) -> None:
    import spectramr.models.layers.complex_conv as mod

    calls = []
    build = mod._interleaved_block
    monkeypatch.setattr(
        mod, "_interleaved_block", lambda *a, **k: calls.append(1) or build(*a, **k)
    )
    convs, x = [cls(2, 2, 3), cls(2, 2, 3)], torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        want = [m(x) for m in convs]
        calls.clear()
        with mod.fixed_complex_weights():
            got = [[m(x) for m in convs] for _ in range(3)]
        assert len(calls) == 2
        assert all(torch.equal(g, w) for step in got for g, w in zip(step, want, strict=True))
        convs[0].weight_real.mul_(2.0)
        assert not torch.equal(convs[0](x), want[0])  # nothing outlives the scope


def test_fixed_weights_scope_leaves_gradient_calls_alone() -> None:
    from spectramr.models.layers.complex_conv import fixed_complex_weights

    m, x = ComplexConv2d(2, 2, 3), torch.randn(1, 4, 8, 8)
    with fixed_complex_weights():
        with torch.no_grad():
            m(x)
        m(x).sum().backward()
    assert m.weight_real.grad is not None
