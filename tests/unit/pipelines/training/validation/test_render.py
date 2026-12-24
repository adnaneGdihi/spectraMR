"""``_percentile_window``: parity with a per-sample ``torch.quantile`` reference, and no host sync."""

from __future__ import annotations

import pytest
import torch

from spectramr.pipelines.training.validation.render import _percentile_window


def _reference(img: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(img, dtype=torch.float32)
    for i in range(img.shape[0]):
        s = img[i].float()
        flat = s.reshape(-1)
        vmin, vmax = torch.quantile(flat, 0.005).item(), torch.quantile(flat, 0.995).item()
        if vmax - vmin < 1e-8:
            vmin, vmax = float(flat.min()), float(flat.max())
        rng = vmax - vmin
        out[i] = torch.zeros_like(s) if rng < 1e-8 else ((s - vmin) / rng).clamp(0, 1)
    return out


def _batch() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.rand(5, 2, 33, 31, generator=g)
    x[0] = 0.0  # constant frame renders black
    x[1, :, :-1] = 0.0  # sparse frame: the percentile span collapses, min-max takes over
    x[1, 0, -1, -1] = 7.0
    return x


def test_window_matches_the_per_sample_quantile_reference() -> None:
    x = _batch()
    torch.testing.assert_close(_percentile_window(x), _reference(x), atol=1e-5, rtol=1e-5)


def test_a_nan_pixel_stays_nan_and_its_sample_is_windowed_without_it() -> None:
    x = _batch()
    x[3, 0, :9] = float("nan")
    x[4] = float("nan")
    out = _percentile_window(x)
    known = ~torch.isnan(x[3])
    assert torch.equal(torch.isnan(out[3]), ~known) and torch.isnan(out[4]).all()
    alone = _reference(x[3][known][None])[0]
    torch.testing.assert_close(out[3][known], alone, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out[:3], _reference(x[:3]), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync debug mode needs CUDA")
def test_window_does_not_sync_the_host() -> None:
    x = _batch().cuda()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _percentile_window(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")
