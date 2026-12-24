"""PSNR with a declared range: the range is filled on the device, the value is unchanged."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.metrics.evaluation_metrics import PSNR


def test_declared_range_matches_the_closed_form() -> None:
    gen = torch.Generator().manual_seed(0)
    target = torch.rand(3, 1, 16, 16, generator=gen)
    pred = (target + 0.05 * torch.randn(3, 1, 16, 16, generator=gen)).clamp(0, 1)
    mse = (pred - target).pow(2).flatten(1).mean(1)
    expected = (20 * torch.log10(torch.tensor(1.0) / (mse.sqrt() + 1e-10))).mean()
    assert torch.equal(PSNR()(pred, target, data_range=1.0), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sync detection needs CUDA")
def test_declared_range_does_not_sync() -> None:
    target = torch.rand(2, 1, 16, 16, device="cuda")
    metric = PSNR(device="cuda")
    metric(target, target, data_range=1.0)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        metric(target * 0.9, target, data_range=1.0)
    finally:
        torch.cuda.set_sync_debug_mode("default")
