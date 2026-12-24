"""The route to ``spectramr_io`` and the blur it serves."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from spectramr_io import dispatch

from spectramr.core.library_route import library_serves, separable_blur

_OP = "transform:correlate1d"
_KERNEL = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64)


def _reference(img: torch.Tensor) -> torch.Tensor:
    c = img.shape[1]
    k = _KERNEL.to(img)
    out = F.conv2d(F.pad(img, (1, 1, 0, 0), mode="reflect"), k.expand(c, 1, 1, -1), groups=c)
    return F.conv2d(
        F.pad(out, (0, 0, 1, 1), mode="reflect"), k.view(-1, 1).expand(c, 1, -1, 1), groups=c
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_blur_matches_the_torch_convolution(dtype: torch.dtype) -> None:
    img = torch.rand(2, 3, 17, 24, generator=torch.Generator().manual_seed(0), dtype=dtype)
    torch.testing.assert_close(separable_blur(img, _KERNEL), _reference(img))


def test_blur_of_a_non_contiguous_view() -> None:
    img = torch.rand(2, 1, 16, 32, generator=torch.Generator().manual_seed(1))[..., ::2]
    torch.testing.assert_close(separable_blur(img, _KERNEL), _reference(img.contiguous()))


def test_a_graph_keeps_its_gradient_and_skips_the_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dispatch, "op", lambda *a, **k: pytest.fail("library called"))
    img = torch.rand(1, 1, 8, 8, requires_grad=True)
    separable_blur(img, _KERNEL).sum().backward()
    assert img.grad is not None and img.grad.abs().sum() > 0


def test_traced_transforms_and_other_dtypes_are_not_served() -> None:
    assert library_serves(torch.ones(2), _OP)
    assert not library_serves(torch.ones(2, dtype=torch.float16), _OP)
    assert not library_serves(torch.empty(0), _OP)
    assert not library_serves(torch.empty(2, device="meta"), _OP)
    seen: list[bool] = []
    torch.func.vmap(lambda v: (seen.append(library_serves(v, _OP)), v)[1])(torch.ones(2, 2))
    assert seen == [False]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cuda_blur_stays_on_torch_without_a_host_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dispatch, "op", lambda *a, **k: pytest.fail("library called on CUDA"))
    img = torch.rand(2, 3, 64, 64, device="cuda")
    want = _reference(img)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = separable_blur(img, _KERNEL)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert got.device == img.device
    torch.testing.assert_close(got, want)
