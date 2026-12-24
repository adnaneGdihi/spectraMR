"""The stitch equals an independent plain-torch reference, window by window."""

from __future__ import annotations

import itertools

import pytest
import torch
import torch.nn.functional as F

from spectramr.infrastructure.inference.sliding_window import (
    sliding_window_inference,
    sliding_window_inference_2d,
)


def _reference(x, roi, predictor, per_call, overlap, mode):
    """Pad, cut at stride int(p * (1 - overlap)), blend one window at a time, divide."""
    size = x.shape[2:]
    stride = [max(1, int(p * (1 - overlap))) for p in roi]
    pad = [
        (s - (n - p) % s) % s if n > p else p - n for n, p, s in zip(size, roi, stride, strict=True)
    ]
    mirrored = all(q < n for q, n in zip(pad, size, strict=True))
    flat = [q for q in reversed(pad) for q in (0, q)]
    xp = F.pad(x, flat, mode="reflect" if mirrored else "replicate")
    axes = [
        torch.exp(-((torch.arange(p, dtype=torch.float32) - (p - 1) / 2) ** 2) / (2 * (p / 8) ** 2))
        for p in roi
    ]
    w = torch.ones(*roi)
    if mode == "gaussian":
        w = axes[0]
        for a in axes[1:]:
            w = w[..., None] * a
    starts = itertools.product(
        *[range(0, n - p + 1, s) for n, p, s in zip(xp.shape[2:], roi, stride, strict=True)]
    )
    acc = cnt = None
    for st in starts:
        sl = (slice(None), slice(None), *[slice(a, a + p) for a, p in zip(st, roi, strict=True)])
        pred = predictor(xp[sl])
        if acc is None:
            acc = torch.zeros(x.shape[0], pred.shape[1], *xp.shape[2:])
            cnt = torch.zeros(1, 1, *xp.shape[2:])
        acc[sl] += pred * w
        cnt[sl] += w
    out = acc / cnt.clamp(min=1e-8)
    return out[(slice(None), slice(None), *[slice(0, n) for n in size])]


def _predictor(p: torch.Tensor) -> torch.Tensor:
    return torch.tanh(p) + 0.1 * p.mean(dim=1, keepdim=True)


@pytest.mark.parametrize("mode", ["gaussian", "constant"])
@pytest.mark.parametrize(
    ("shape", "roi", "per_call", "overlap"),
    [((2, 1, 12, 10, 9), (6, 6, 5), 1, 0.25), ((1, 2, 10, 9, 8), (4, 5, 4), 1, 0.5)],
)
def test_the_3d_stitch_matches_the_reference(mode, shape, roi, per_call, overlap) -> None:
    torch.manual_seed(0)
    x = torch.randn(shape)
    got = sliding_window_inference(x, roi, _predictor, per_call, overlap, mode)
    torch.testing.assert_close(got, _reference(x, roi, _predictor, per_call, overlap, mode))


@pytest.mark.parametrize("mode", ["gaussian", "constant"])
@pytest.mark.parametrize("shape", [(1, 1, 50, 70), (2, 2, 12, 7)])
def test_the_2d_stitch_matches_the_reference(mode, shape) -> None:
    torch.manual_seed(0)
    x = torch.randn(shape)
    got = sliding_window_inference_2d(x, (16, 16), _predictor, 0.5, mode)
    torch.testing.assert_close(got, _reference(x, (16, 16), _predictor, 1, 0.5, mode))


@pytest.mark.parametrize("bad", [{"mode": "bogus"}, {"overlap": 1.0}])
def test_an_unknown_mode_or_overlap_raises(bad) -> None:
    with pytest.raises(ValueError):
        sliding_window_inference_2d(torch.zeros(1, 1, 8, 8), (4, 4), _predictor, **bad)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["gaussian", "constant"])
def test_the_cuda_stitch_matches_the_cpu_stitch(mode) -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 2, 40, 45)
    cpu = sliding_window_inference_2d(x, (16, 16), _predictor, 0.5, mode)
    gpu = sliding_window_inference_2d(x.cuda(), (16, 16), _predictor, 0.5, mode)
    assert gpu.is_cuda
    torch.testing.assert_close(gpu.cpu(), cpu, rtol=1e-5, atol=1e-6)
    x3 = torch.randn(1, 1, 12, 14, 10)
    cpu3 = sliding_window_inference(x3, (6, 6, 5), _predictor, 2, 0.25, mode)
    gpu3 = sliding_window_inference(x3.cuda(), (6, 6, 5), _predictor, 2, 0.25, mode)
    torch.testing.assert_close(gpu3.cpu(), cpu3, rtol=1e-5, atol=1e-6)
