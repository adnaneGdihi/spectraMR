"""KSpacePad: the cached, scale-folded window equals the per-call formula bitwise."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.crop_pad import KSpacePad


def _reference(pad: KSpacePad, x: torch.Tensor, new_h: int, new_w: int) -> torch.Tensor:
    _, _, h, w = x.shape
    wh = pad._tukey_1d(h, pad.taper_fraction, x.device, x.dtype)
    ww = pad._tukey_1d(w, pad.taper_fraction, x.device, x.dtype)
    y = x * torch.outer(wh, ww).view(1, 1, h, w)
    top, left = new_h // 2 - h // 2, new_w // 2 - w // 2
    y = F.pad(y, (left, new_w - w - left, top, new_h - h - top))
    return y * (new_w / w)


@pytest.mark.parametrize(("target", "scale"), [(None, 2), (None, 4), ((24, 24), 2), ((16, 24), 2)])
def test_matches_the_per_call_window(target, scale) -> None:
    torch.manual_seed(0)
    pad = KSpacePad(scale_factor=scale)
    x = (
        torch.randn(2, 3, 8, 16, requires_grad=True)
        if target != (24, 24)
        else torch.randn(2, 3, 16, 16, requires_grad=True)
    )
    new_h, new_w = target or (x.shape[2] * scale, x.shape[3] * scale)
    got = pad(x, target)
    want = _reference(pad, x, new_h, new_w)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    g = torch.randn_like(got)
    torch.testing.assert_close(
        torch.autograd.grad(got, x, g)[0], torch.autograd.grad(want, x, g)[0], rtol=0, atol=0
    )


def test_window_is_built_once_per_shape() -> None:
    pad = KSpacePad()
    x = torch.randn(1, 2, 8, 8)
    pad(x)
    pad(x)
    pad(torch.randn(1, 2, 4, 4))
    assert len(pad._windows) == 2


def test_inference_mode_does_not_poison_the_cache_for_training() -> None:
    pad = KSpacePad()
    x = torch.randn(1, 2, 8, 8)
    with torch.inference_mode():
        pad(x)
    assert not pad._windows
    pad(x.requires_grad_()).sum().backward()
