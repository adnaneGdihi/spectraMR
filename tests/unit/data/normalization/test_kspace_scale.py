"""``data/normalization/kspace_scale.py``: the ACS band and window and the scale domains."""

from __future__ import annotations

import pytest  # type: ignore
import torch

from spectramr.data.normalization.kspace_scale import (
    KSPACE_SCALE_DOMAINS,
    acs_band_rows,
    acs_window,
    kspace_image_domain_scale,
)


def test_the_acs_band_is_centred_on_the_dc_row():
    band = acs_band_rows(16, 0.25)
    assert band == slice(6, 10) and band.start <= 8 < band.stop
    assert acs_band_rows(16, 0.0, min_lines=0) == slice(8, 8)


def test_the_acs_window_spans_both_axes():
    rows, cols = acs_window(16, 12, 0.25)  # n = round(0.25 * width) on both axes
    assert (rows, cols) == (slice(7, 10), slice(5, 8))


def test_the_scale_domains_name_kspace_image_and_acs():
    assert {"kspace", "image", "acs"} <= set(KSPACE_SCALE_DOMAINS)


def test_single_coil_magnitude_runs_the_native_abs(monkeypatch) -> None:
    from spectramr.infrastructure.physics import coil_native

    calls = []
    real = coil_native.magnitude
    monkeypatch.setattr(coil_native, "magnitude", lambda x: calls.append(1) or real(x))
    k = torch.randn(1, 8, 8, dtype=torch.complex64)
    assert kspace_image_domain_scale(k) > 0
    assert calls


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_single_coil_magnitude_runs_the_cuda_op(monkeypatch) -> None:
    from tests.unit.infrastructure.physics._sio_spy import spy_ops

    k = torch.randn(1, 1, 16, 12, dtype=torch.complex64)
    ref = kspace_image_domain_scale(k, channel_dim=1, percentile=0.99, eps=1e-8)
    seen = spy_ops(monkeypatch)
    got = kspace_image_domain_scale(k.cuda(), channel_dim=1, percentile=0.99, eps=1e-8)
    assert ("coils:magnitude", "cuda") in seen
    torch.testing.assert_close(got.cpu(), ref, rtol=1e-5, atol=1e-6)
