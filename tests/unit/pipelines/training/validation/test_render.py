"""``_percentile_window``: parity with a per-sample ``torch.quantile`` reference, and no host sync."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.pipelines.training.validation.images import log_validation_images
from spectramr.pipelines.training.validation.render import _percentile_window, _slices_to_show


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


def test_preview_skips_the_air_at_both_ends_of_a_volume() -> None:
    volume = torch.zeros(64, 1, 16, 16)
    volume[20:44, :, 4:12, 4:12] = 1.0
    volume[15:20, :, 8, 8] = 1.0  # the tip of the head is not a useful picture
    shown = _slices_to_show(volume, 4)
    assert len(set(shown)) == 4
    assert all(20 <= i < 44 for i in shown)


def test_preview_keeps_a_small_batch_whole_and_a_blank_one_bounded() -> None:
    assert _slices_to_show(torch.zeros(3, 1, 8, 8), 4) == [0, 1, 2]
    assert len(_slices_to_show(torch.zeros(9, 1, 8, 8), 4)) == 4


def test_saved_pair_and_logged_input_show_the_same_slices_with_signal() -> None:
    target = torch.zeros(32, 1, 16, 16)
    for i in range(10, 22):
        target[i, :, 2:14, 2:14] = 1.0
        target[i, 0, 0, 0] = 2.0 + i  # names the slice
    saved, logged = {}, {}
    vp = SimpleNamespace(
        capture_images=True,
        logging_config=SimpleNamespace(images=SimpleNamespace(log_validation=True)),
        max_images_per_batch=4,
        log_difference_images=True,
        log_input_images=True,
        save_validation_images=True,
    )
    log_validation_images(
        vp,
        SimpleNamespace(),
        10,
        1,
        None,
        SimpleNamespace(save_images_batch=lambda **kw: saved.update(kw)),
        SimpleNamespace(images=lambda d, _i: logged.update(d), flush=lambda: None),
        (target.clone(), target, target.clone()),
    )
    assert saved["real_images"].shape[0] == 4
    assert (saved["real_images"].amax(dim=(1, 2, 3)) > 0).all()
    torch.testing.assert_close(saved["real_images"], saved["fake_images"])
    named = logged["val/inputs"][:, 0, 0, 0]
    assert named.tolist() == [2.0 + i for i in _slices_to_show(target, 4)]
