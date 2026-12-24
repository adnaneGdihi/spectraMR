"""``data/normalization/image_math.py``: the image normalizers and their dispatcher."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.normalization.image_math import (
    compute_magnitude,
    denormalize_percentile,
    magnitude_pairs,
    normalize_minmax,
    normalize_percentile,
    normalize_tensor,
    normalize_zscore,
)
from spectramr.data.normalization.strategy import NormalizationConfig, NormalizationStrategy
from tests.unit.data.normalization.conftest import eps_of
from tests.unit.data.normalization.conftest import seeded_input as _k
from tests.unit.infrastructure.physics._sio_spy import spy_ops


def test_percentile_divides_and_its_inverse_restores():
    x = torch.linspace(0.5, 4.0, 64).reshape(1, 8, 8)
    out, scale = normalize_percentile(x, percentile=0.99, clamp=False)
    assert torch.allclose(denormalize_percentile(out, scale), x)


def test_zscore_and_minmax_land_where_they_say():
    x = torch.randn(1, 6, 7, generator=torch.Generator().manual_seed(0)) * 3 + 2
    z, _ = normalize_zscore(x)
    assert abs(float(z.mean())) < 1e-5 and abs(float(z.std()) - 1) < 1e-3
    m, _ = normalize_minmax(x)
    assert float(m.min()) == 0.0 and abs(float(m.max()) - 1.0) < 1e-6


def test_magnitude_of_a_complex_tensor_and_the_none_dispatch():
    x = torch.complex(torch.full((1, 2, 2), 3.0), torch.full((1, 2, 2), 4.0))
    assert torch.allclose(compute_magnitude(x), torch.full((1, 2, 2), 5.0), atol=1e-6)
    y = torch.rand(1, 4, 4)
    assert normalize_tensor(y, NormalizationConfig(strategy=NormalizationStrategy.NONE)) is y


def _permuted(shape, seed=0, scale=300.0):
    """Data in a Fortran-order layout (as NIfTI loads); the host entries must not see its strides."""
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(*reversed(shape), generator=g) * scale + 2).permute(
        *reversed(range(len(shape)))
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zscore_runs_norm_zscore_within_the_mean_rounding(monkeypatch, dtype):
    """The statistics accumulate in float64 now (torch's float32 sum before): the mean may move by
    an ulp of itself, so the output moves by at most that over the std, never more."""
    seen = spy_ops(monkeypatch)
    x = _permuted((1, 40, 33, 3)).to(dtype)
    mean, std = x.mean(), x.std() + 1e-8
    got, (m, _) = normalize_zscore(x, eps=1e-8)
    assert seen == [("norm:zscore", "cpu")]
    tol = 2 * eps_of(dtype) * float(mean.abs()) / float(std)
    torch.testing.assert_close(got, (x - mean) / std, rtol=0.0, atol=tol + eps_of(dtype) * 8)
    assert abs(float(m) - float(mean)) <= 2 * eps_of(dtype) * float(mean.abs())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("out_range", [(0.0, 1.0), (-1.0, 1.0)])
def test_minmax_runs_norm_minmax_bitwise_the_torch_path(monkeypatch, dtype, out_range):
    seen = spy_ops(monkeypatch)
    x = _permuted((1, 20, 18, 5)).to(dtype)
    lo, hi = x.min(), x.max()
    want = (x - lo) / (hi - lo) * (out_range[1] - out_range[0]) + out_range[0]
    got, _ = normalize_minmax(x, out_range=out_range)
    assert seen == [("norm:minmax", "cpu")] and torch.equal(got, want)
    flat = torch.full((1, 4, 4), 3.0, dtype=dtype)
    assert torch.equal(normalize_minmax(flat)[0], flat)




def test_the_norm_ops_refuse_a_tensor_that_requires_grad():
    with pytest.raises(ValueError, match="requires grad"):
        normalize_zscore(torch.rand(1, 4, 4, requires_grad=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("fn", [normalize_zscore, normalize_minmax])
def test_zscore_and_minmax_on_cuda_are_sync_free_and_match_the_host(fn):
    x = _permuted((1, 24, 20, 3))
    host = fn(x)[0]
    xd = x.cuda()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        dev = fn(xd)[0]
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.testing.assert_close(dev.cpu(), host, rtol=8 * eps_of(torch.float32), atol=1e-6)


def _torch_percentile(data, percentile=0.99, eps=1e-8, out_range=(0.0, 1.0), clamp=True, min_scale=0.0):
    """The torch body ``normalize_percentile`` had before ``norm:percentile``: the parity reference."""
    magnitude = compute_magnitude(data, eps=eps)
    scale = torch.quantile(magnitude.flatten().float(), percentile)
    scale = torch.clamp(scale, min=max(eps, min_scale))
    normalized = data / scale
    if out_range[0] != 0.0 or out_range[1] != 1.0:
        if clamp:
            normalized = torch.clamp(normalized, 0.0, 1.0)
        normalized = normalized * (out_range[1] - out_range[0]) + out_range[0]
    elif clamp:
        normalized = torch.clamp(normalized, out_range[0], out_range[1])
    if torch.isnan(normalized.sum()) and torch.isnan(normalized).any():
        normalized = torch.nan_to_num(normalized, nan=out_range[0])
    return normalized, scale


_LAYOUTS = [(3, 16, 16), (2, 16, 16), (4, 2, 16, 16), (4, 12, 10), (5, 6, 2), (3, 7)]


@pytest.mark.parametrize("shape", _LAYOUTS)
def test_magnitude_pairs_reads_the_layout_compute_magnitude_reads(shape):
    x = _k(torch.float32, shape)
    pairs = magnitude_pairs(x)
    if pairs is None:
        want = torch.abs(x).flatten()
    else:
        pre, post = pairs
        p = x.reshape(pre, 2, post)
        want = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2 + 1e-8).flatten()
    torch.testing.assert_close(want, compute_magnitude(x).flatten(), rtol=0.0, atol=0.0)


def _frozen_compute_magnitude(data, eps=1e-8):
    """``compute_magnitude`` as it was before the layout classifier was shared: the branch-order reference."""
    if torch.is_complex(data):
        return torch.abs(data)
    if data.ndim >= 3 and data.shape[1] == 2:
        return torch.sqrt(data[:, 0:1] ** 2 + data[:, 1:2] ** 2 + eps)
    if data.ndim >= 2 and data.shape[0] == 2:
        return torch.sqrt(data[0:1] ** 2 + data[1:2] ** 2 + eps)
    if data.ndim <= 2 and data.shape[-1] == 2:
        return torch.sqrt(data[..., 0:1] ** 2 + data[..., 1:2] ** 2 + eps)
    if data.ndim >= 3 and data.shape[0] % 2 == 0:
        view = data.view(data.shape[0] // 2, 2, *data.shape[1:])
        return torch.sqrt(view[:, 0:1] ** 2 + view[:, 1:2] ** 2 + eps)
    return torch.abs(data)


_AMBIGUOUS = [(1, 2, 2, 2), (2, 5, 4), (2, 2, 2), (4, 5, 4), (6, 2, 3), (7, 2), (2, 2), (5, 2), (3, 7), (8,), (2,), (4, 3, 2, 2)]


@pytest.mark.parametrize("shape", _AMBIGUOUS)
def test_the_shared_layout_classifier_keeps_every_ambiguous_shape_on_its_old_branch(shape):
    x = _k(torch.float32, shape)
    got, want = compute_magnitude(x), _frozen_compute_magnitude(x)
    assert got.shape == want.shape and torch.equal(got, want)
    pairs = magnitude_pairs(x)
    if pairs is not None:
        pre, post = pairs
        p = x.reshape(pre, 2, post)
        assert torch.equal(torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2 + 1e-8).flatten(), got.flatten())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("kw", [{}, {"percentile": 0.5}, {"out_range": (-1.0, 2.0)}, {"min_scale": 5.0}])
def test_percentile_runs_norm_percentile_bitwise_the_torch_body(monkeypatch, dtype, kw):
    """norm:percentile follows torch.quantile's rank rule: the scale and the output match bit for bit
    at every served dtype (the complex clamp raises in both)."""
    seen = spy_ops(monkeypatch)
    shapes = [(3, 16, 16)] if dtype.is_complex else _LAYOUTS
    kw = {**kw, "clamp": False} if dtype.is_complex else kw
    for shape in shapes:
        x = _k(dtype, shape)
        want, want_scale = _torch_percentile(x, **kw)
        got, scale = normalize_percentile(x, **kw)
        assert torch.equal(got, want) and torch.equal(scale, want_scale) and scale.dtype == torch.float32
    assert seen == [("norm:percentile", "cpu")] * len(shapes)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
@pytest.mark.parametrize("kind", ["constant", "zeros", "nan", "inf"])
def test_percentile_edge_inputs_match_the_torch_body(dtype, kind):
    x = _k(dtype, (3, 16, 16))
    flat = x.view(-1) if not dtype.is_complex else torch.view_as_real(x).view(-1)
    if kind == "constant":
        x = torch.full_like(x, 3.0)
    elif kind == "zeros":
        x = torch.zeros_like(x)
    else:
        flat[5] = float("nan") if kind == "nan" else float("inf")
    kw = {"clamp": False} if dtype.is_complex else {}
    want, want_scale = _torch_percentile(x, **kw)
    got, scale = normalize_percentile(x, **kw)
    torch.testing.assert_close(got, want, rtol=0.0, atol=0.0, equal_nan=True)
    torch.testing.assert_close(scale, want_scale, rtol=0.0, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("n", [7, 100, 4097, 100_003])
@pytest.mark.parametrize("q", [0.01, 0.5, 0.95, 0.99, 1.0])
def test_percentile_rank_rounding_is_torch_quantiles(n, q):
    x = _k(torch.float32, (1, 1, n), seed=n)
    assert torch.equal(normalize_percentile(x, percentile=q)[1], _torch_percentile(x, percentile=q)[1])


def test_percentile_parity_test_is_not_vacuous():
    """Planted violations: a changed percentile or eps moves the output, so equality above means something."""
    x = _k(torch.float32, (4, 2, 16, 16))
    got = normalize_percentile(x)[0]
    assert not torch.equal(got, _torch_percentile(x, percentile=0.98)[0])
    assert not torch.equal(got, _torch_percentile(x, eps=1e-2)[0])


def test_percentile_a_permuted_input_needs_no_copy_and_integers_become_float32():
    x = _permuted((1, 20, 18, 5), scale=1.0)
    assert not x.is_contiguous()
    assert torch.equal(normalize_percentile(x)[0], normalize_percentile(x.contiguous())[0])
    ints = (torch.rand(3, 16, 16) * 200).to(torch.int16)
    want = _torch_percentile(ints, clamp=False)[0]
    got = normalize_percentile(ints, clamp=False)[0]
    assert got.dtype == torch.float32 and torch.equal(got, want)
    with pytest.raises(TypeError, match="normalize_percentile computes in float32 or float64"):
        normalize_percentile(torch.rand(3, 16, 16).half())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
def test_percentile_on_cuda_is_sync_free_and_matches_the_host(dtype):
    x = _k(dtype, (3, 32, 32))
    kw = {"clamp": False} if dtype.is_complex else {}
    host, host_scale = normalize_percentile(x, **kw)
    xd = x.cuda()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        dev, scale = normalize_percentile(xd, **kw)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.testing.assert_close(dev.cpu(), host, rtol=8 * eps_of(torch.float32), atol=1e-6)
    torch.testing.assert_close(scale.cpu(), host_scale, rtol=4 * eps_of(torch.float32), atol=0)


@pytest.mark.parametrize(
    "shape",
    [(3, 2, 4, 4), (2, 5, 5), (7, 2), (6, 4, 4)],
    ids=["channel", "leading", "trailing", "stacked"],
)
def test_compute_magnitude_reads_each_layout_as_real_imag_pairs(shape):
    x = torch.randn(shape)
    out = compute_magnitude(x, eps=0.0)
    pre, post = magnitude_pairs(x)
    pairs = x.reshape(pre, 2, post)
    assert torch.allclose(out.reshape(-1), torch.sqrt(pairs[:, 0] ** 2 + pairs[:, 1] ** 2).reshape(-1))
