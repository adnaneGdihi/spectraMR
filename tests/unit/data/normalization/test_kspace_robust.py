"""``data/normalization/kspace_robust.py``: the robust normaliser, its inverse and the host scale rules."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.normalization.kspace_robust import (
    denormalize_kspace_robust,
    normalize_kspace_robust,
)
from tests.unit.data.normalization.conftest import eps_of
from tests.unit.data.normalization.conftest import seeded_input as _k
from tests.unit.infrastructure.physics._sio_spy import spy_ops


def _norm_ops(seen):
    """The ``norm:`` rows; the torch reference bodies below dispatch ``transform:unary`` too."""
    return [row for row in seen if row[0].startswith("norm:")]


def test_the_robust_scale_round_trips():
    g = torch.Generator().manual_seed(2)
    k = torch.complex(torch.randn(2, 8, 8, generator=g), torch.randn(2, 8, 8, generator=g)) * 9
    out, scale = normalize_kspace_robust(k, percentile=0.99)
    assert torch.allclose(denormalize_kspace_robust(out, scale), k, rtol=1e-5, atol=1e-5)


def _torch_normalize(
    data, *, percentile=0.99, log_scaling=False, scale=None, channel_dim=0, eps=1e-8
):
    """The torch body ``normalize_kspace_robust`` had before ``norm:kspace_normalize``."""
    from spectramr.core.quantile import robust_quantile
    from spectramr.data.normalization.image_math import compute_magnitude
    from spectramr.data.normalization.kspace_log import compress_kspace_log

    if scale is None:
        magnitude = compute_magnitude(data, eps=eps)
        scale = robust_quantile(magnitude.flatten().float(), percentile)
        scale = torch.clamp(scale, min=eps)
    elif not torch.is_tensor(scale):
        scale = torch.as_tensor(scale, dtype=torch.float32, device=data.device)
    out = data / scale
    if log_scaling:
        out = compress_kspace_log(out, channel_dim=channel_dim, eps=eps)
    return out, scale


def _torch_denormalize(data, scale, *, log_scaling=False, channel_dim=0, eps=1e-8):
    from spectramr.data.normalization.kspace_log import decompress_kspace_log

    if log_scaling:
        data = decompress_kspace_log(data, channel_dim=channel_dim, eps=eps)
    return data * scale


_DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]
# (shape, channel_dim): real/imag interleaved along channel_dim, and the layouts compute_magnitude reads.
_CASES = [((4, 12, 10), 0), ((2, 4, 12, 10), 1), ((12, 10, 4), 2)]
# Measured worst case over dtype x layout x {rand, const, zeros, nan, 1e3 gain}: the log step differs
# from torch's by <= 2 eps (normalize) and <= 8.1 eps (float64 denormalize), plain divides by 0.
_LOG_RTOL = 16


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("given", [None, 0.37, "f32"])
def test_normalize_runs_the_native_op_and_matches_the_torch_body(monkeypatch, dtype, log, given):
    seen = spy_ops(monkeypatch)
    cases = [((4, 12, 10), 0)] if dtype.is_complex else _CASES
    for shape, cd in cases:
        k = _k(dtype, shape)
        scale = torch.tensor(0.37, dtype=torch.float32) if given == "f32" else given
        want, want_scale = _torch_normalize(k, log_scaling=log, scale=scale, channel_dim=cd)
        got, got_scale = normalize_kspace_robust(k, log_scaling=log, scale=scale, channel_dim=cd)
        assert torch.equal(got_scale, want_scale)
        eps = eps_of(dtype)
        rtol = _LOG_RTOL * eps if log else 0.0
        torch.testing.assert_close(got, want, rtol=rtol, atol=0.0)
    assert _norm_ops(seen) == [("norm:kspace_normalize", "cpu")] * len(cases)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("log", [False, True])
def test_denormalize_runs_the_native_op_and_matches_the_torch_body(monkeypatch, dtype, log):
    seen = spy_ops(monkeypatch)
    cases = [((4, 12, 10), 0)] if dtype.is_complex else _CASES
    for shape, cd in cases:
        k = _k(dtype, shape, gain=0.5)
        for scale in (
            0.37,
            torch.tensor(0.37),
            torch.tensor(0.123456789012345, dtype=torch.float64),
        ):
            want = _torch_denormalize(k, scale, log_scaling=log, channel_dim=cd)
            got = denormalize_kspace_robust(k, scale, log_scaling=log, channel_dim=cd)
            eps = eps_of(dtype)
            torch.testing.assert_close(got, want, rtol=_LOG_RTOL * eps if log else 0.0, atol=0.0)
    assert set(_norm_ops(seen)) == {("norm:kspace_denormalize", "cpu")}


@pytest.mark.parametrize("kind", ["constant", "zeros", "nan"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_normalize_edge_inputs_match_the_torch_body(dtype, kind):
    k = _k(dtype, (4, 12, 10))
    if kind == "constant":
        k = torch.full_like(k, 2.0)
    elif kind == "zeros":
        k = torch.zeros_like(k)
    else:
        k.reshape(-1)[5] = float("nan")
    for log in (False, True):
        want, ws = _torch_normalize(k, log_scaling=log)
        got, gs = normalize_kspace_robust(k, log_scaling=log)
        torch.testing.assert_close(gs, ws, rtol=0.0, atol=0.0, equal_nan=True)
        torch.testing.assert_close(
            got, want, rtol=_LOG_RTOL * 1.2e-7 if log else 0.0, atol=0.0, equal_nan=True
        )


def test_the_kspace_parity_tolerance_is_not_vacuous():
    """Planted violations: another eps, another ceiling or a wrong channel_dim leave the tolerance."""
    k = _k(torch.float32, (2, 4, 12, 10), gain=3.0)
    got, _ = normalize_kspace_robust(k, log_scaling=True, channel_dim=1)
    bad_eps, _ = _torch_normalize(k, log_scaling=True, channel_dim=1, eps=1e-1)
    bad_cd, _ = _torch_normalize(k, log_scaling=True, channel_dim=2)
    for bad in (bad_eps, bad_cd):
        assert not torch.allclose(got, bad, rtol=_LOG_RTOL * 1.2e-7, atol=0.0)
    out = denormalize_kspace_robust(torch.full((2, 3, 3), 40.0), 1.0, log_scaling=True)
    assert torch.isfinite(out).all() and float(out.max()) < 1e14  # the 30.0 ceiling reaches the op


def test_a_scale_the_host_op_would_round_or_broadcast_raises():
    wide = _k(torch.float64, (4, 12, 10))
    with pytest.raises(ValueError, match="not one"):
        normalize_kspace_robust(wide, scale=torch.tensor(0.123456789012345, dtype=torch.float64))
    with pytest.raises(ValueError, match="one number"):
        normalize_kspace_robust(wide, scale=torch.ones(4, 1, 1))
    with pytest.raises(ValueError, match="even channel count"):
        normalize_kspace_robust(_k(torch.float32, (3, 12, 10)), log_scaling=True, scale=1.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_denormalize_takes_one_scale_per_row(monkeypatch, dtype):
    k = _k(dtype, (3, 4, 12, 10), gain=0.5)
    scales = torch.tensor([0.5, 2.0, 40.0]).reshape(3, 1, 1, 1)
    seen = spy_ops(monkeypatch)
    got = denormalize_kspace_robust(k, scales, log_scaling=True, channel_dim=1)
    rows = [k[i : i + 1] for i in range(3)]
    want = torch.cat(
        [
            denormalize_kspace_robust(r, float(s), log_scaling=True, channel_dim=1)
            for r, s in zip(rows, scales, strict=True)
        ]
    )
    assert torch.equal(got, want) and set(seen) == {("norm:kspace_denormalize", "cpu")}
    with pytest.raises(ValueError, match="one per row"):
        denormalize_kspace_robust(k, torch.ones(3, 4, 1, 1), channel_dim=1)


def test_a_permuted_kspace_needs_no_copy():
    k = _k(torch.float32, (10, 12, 4)).permute(2, 1, 0)
    assert not k.is_contiguous()
    for log in (False, True):
        a, _ = normalize_kspace_robust(k, log_scaling=log)
        b, _ = normalize_kspace_robust(k.contiguous(), log_scaling=log)
        assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
def test_kspace_normalizers_on_cuda_are_sync_free_and_match_the_host(dtype):
    k = _k(dtype, (4, 32, 32))
    host, hs = normalize_kspace_robust(k, log_scaling=True)
    host_back = denormalize_kspace_robust(host, hs, log_scaling=True)
    kd = k.cuda()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        dev, ds = normalize_kspace_robust(kd, log_scaling=True)
        back = denormalize_kspace_robust(dev, ds, log_scaling=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    eps = eps_of(torch.float32)
    torch.testing.assert_close(dev.cpu(), host, rtol=16 * eps, atol=1e-6)
    torch.testing.assert_close(back.cpu(), host_back, rtol=64 * eps, atol=1e-5)
