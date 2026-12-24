"""circular_pad2d equals F.pad(mode="circular") in value and in first and second derivatives."""

import pytest
import torch
import torch.nn.functional as F

from spectramr.models.layers.circular_pad import circular_pad2d

PADS = [(1, 1, 1, 1), (2, 0, 0, 3), (0, 0, 1, 1), (3, 1, 2, 2), (5, 5, 4, 4)]


@pytest.mark.parametrize("pad", PADS)
def test_matches_f_pad_and_its_gradient(pad) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4, 5, dtype=torch.double, requires_grad=True)
    want = F.pad(x, pad, mode="circular")
    got = circular_pad2d(x, pad)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    g = torch.randn_like(want)
    (gw,) = torch.autograd.grad(want, x, g)
    (gg,) = torch.autograd.grad(got, x, g)
    torch.testing.assert_close(gg, gw, rtol=0, atol=1e-12)


def test_gradcheck_and_double_backward() -> None:
    x = torch.randn(1, 2, 3, 4, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: circular_pad2d(t, (1, 2, 1, 0)), (x,))
    assert torch.autograd.gradgradcheck(lambda t: circular_pad2d(t, (1, 2, 1, 0)), (x,))


def test_complex_input() -> None:
    x = torch.randn(1, 2, 4, 4, dtype=torch.cdouble)
    torch.testing.assert_close(
        circular_pad2d(x, (1, 1, 1, 1)), F.pad(x, (1, 1, 1, 1), mode="circular")
    )


@pytest.mark.parametrize("pad", [(6, 0, 0, 0), (0, 0, 0, 5), (-1, 0, 0, 0)])
def test_rejects_wider_than_input_or_negative(pad) -> None:
    with pytest.raises(ValueError):
        circular_pad2d(torch.randn(1, 1, 4, 5), pad)


def test_backward_records_no_slice_nodes() -> None:
    x = torch.randn(1, 2, 6, 6, requires_grad=True)
    with torch.profiler.profile() as prof:
        circular_pad2d(x, (1, 1, 1, 1)).square().sum().backward()
    names = {e.key for e in prof.key_averages()}
    assert not any("SliceBackward" in n or "CopySlices" in n for n in names)


def test_a_traced_circular_conv_saves_and_reloads(tmp_path) -> None:
    """Tracing keeps F.pad, so ``spectramr export``'s trace-and-save still works."""
    from spectramr.models.layers.complex_conv import ComplexConv2d

    m = ComplexConv2d(2, 2, 3, padding=1, padding_mode="circular").eval()
    x = torch.randn(1, 4, 6, 6)
    traced = torch.jit.trace(m, x)
    torch.jit.save(traced, str(tmp_path / "m.pt"))
    torch.testing.assert_close(torch.jit.load(str(tmp_path / "m.pt"))(x), m(x))


@pytest.mark.parametrize("pad", [(1, 2, 3, 0), (0, 3, 1, 2), (2, 2, 2, 2)])
def test_forward_is_bitwise_the_two_cat_wrap(pad) -> None:
    x = torch.randn(2, 3, 9, 11, requires_grad=True)
    left, right, top, bottom = pad

    def wrap(t, before, after, dim):
        n = t.shape[dim]
        parts = [t.narrow(dim, n - before, before), t, t.narrow(dim, 0, after)]
        return torch.cat([p for p in parts if p.shape[dim]], dim=dim)

    expected = wrap(wrap(x.detach(), left, right, -1), top, bottom, -2)
    assert torch.equal(circular_pad2d(x, pad).detach(), expected)
