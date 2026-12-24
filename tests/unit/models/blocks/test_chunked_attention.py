"""chunked_softmax_attention equals SDPA in value and first derivatives."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from spectramr.models.blocks import chunked_attention as ca
from spectramr.models.blocks.chunked_attention import (
    chunked_softmax_attention,
    prefers_chunked_attention,
)


@pytest.mark.parametrize(
    ("n_q", "n_k", "chunk"), [(37, 37, 8), (64, 50, 64), (20, 33, 7), (5, 9, 1)]
)
@pytest.mark.parametrize("scale", [1.0, 0.3])
def test_matches_sdpa_with_gradients(n_q, n_k, chunk, scale) -> None:
    torch.manual_seed(0)
    q = torch.randn(2, 3, n_q, 6, dtype=torch.double, requires_grad=True)
    k = torch.randn(2, 3, n_k, 6, dtype=torch.double, requires_grad=True)
    v = torch.randn(2, 3, n_k, 5, dtype=torch.double, requires_grad=True)
    got = chunked_softmax_attention(q, k, v, scale=scale, chunk=chunk)
    want = F.scaled_dot_product_attention(q, k, v, scale=scale)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
    g = torch.randn_like(got)
    for a, b in zip(
        torch.autograd.grad(got, (q, k, v), g), torch.autograd.grad(want, (q, k, v), g), strict=True
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-11)


def test_gradcheck() -> None:
    q, k, v = (torch.randn(1, 2, 7, 3, dtype=torch.double, requires_grad=True) for _ in range(3))
    assert torch.autograd.gradcheck(
        lambda a, b, c: chunked_softmax_attention(a, b, c, scale=0.7, chunk=3), (q, k, v)
    )


def test_large_logits_stay_finite() -> None:
    q = torch.full((1, 1, 4, 2), 30.0, requires_grad=True)
    k = torch.full((1, 1, 6, 2), 30.0, requires_grad=True)
    v = torch.randn(1, 1, 6, 2, requires_grad=True)
    out = chunked_softmax_attention(q, k, v, scale=1.0, chunk=2)
    out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(q.grad).all()


def test_rejects_a_non_positive_chunk() -> None:
    x = torch.randn(1, 1, 2, 2)
    with pytest.raises(ValueError, match="chunk"):
        chunked_softmax_attention(x, x, x, scale=1.0, chunk=0)


def test_second_derivative_raises() -> None:
    q = torch.randn(1, 1, 3, 2, dtype=torch.double, requires_grad=True)
    (g,) = torch.autograd.grad(
        chunked_softmax_attention(q, q, q, scale=1.0).sum(), q, create_graph=True
    )
    with pytest.raises(RuntimeError):
        g.sum().backward()


def test_dispatch_is_cuda_below_sm70_only(monkeypatch) -> None:
    assert not prefers_chunked_attention(torch.zeros(1))

    class _Fake:
        is_cuda = True
        device = "cuda:0"

    for major, want in ((6, True), (7, False), (8, False)):
        monkeypatch.setattr(ca.torch.cuda, "get_device_capability", lambda _d, m=major: (m, 0))
        assert prefers_chunked_attention(_Fake()) is want


def test_tracing_never_prefers_the_custom_kernel() -> None:
    from spectramr.models.blocks.chunked_attention import prefers_chunked_attention

    seen = []

    def probe(x: torch.Tensor) -> torch.Tensor:
        seen.append(prefers_chunked_attention(x))
        return x + 1

    torch.jit.trace(probe, torch.zeros(2))
    assert seen and not any(seen)
