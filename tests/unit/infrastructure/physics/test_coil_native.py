"""The spectramr_io coil ops against the torch expressions they replaced (CPU)."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics import coil_native as cn
from spectramr.infrastructure.physics.fft_ops import ifft2c, sense_adjoint
from tests.unit.infrastructure.physics._sio_spy import spy_ops


def _c(*shape: int, dtype: torch.dtype = torch.complex64, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=dtype, generator=g)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.float32])
@pytest.mark.parametrize("coil_dim", [0, 1, -3])
def test_unit_rss_matches_torch(dtype, coil_dim):
    maps = _c(3, 4, 5, 6, dtype=dtype)
    ref = maps / torch.sqrt((maps.abs() ** 2).sum(dim=coil_dim, keepdim=True) + 1e-8)
    torch.testing.assert_close(cn.unit_rss(maps, coil_dim, 1e-8), ref)


@pytest.mark.parametrize("per_coil", [1, 2])
def test_zero_coils_matches_multiply(per_coil):
    x = _c(4 * per_coil, 3, 3) if per_coil == 1 else torch.randn(8, 3, 3)
    keep = torch.tensor([True, False, True, False])
    ref = x * keep.repeat_interleave(per_coil).to(x.real.dtype).view(-1, 1, 1)
    torch.testing.assert_close(cn.zero_coils(x, ~keep, per_coil), ref)


def test_keep_sets():
    keep = cn.keep_subset(5, [3, 0])
    assert keep.tolist() == [True, False, False, True, False]
    ref = torch.zeros(6, dtype=torch.bool)
    ref[torch.tensor([4, 1, 0, 2, 3, 5])[:3]] = True
    got = cn.keep_dropout(6, 0.5, 2, True, 3, [4, 1, 0, 2, 3, 5])
    assert got.tolist() == ref.tolist()
    assert cn.keep_dropout(6, 0.5, 2, False, 0, []).all()


@pytest.mark.parametrize("solver", ["svd", "eigh"])
@pytest.mark.parametrize("lines", [None, 4])
def test_bases_span_the_torch_subspace(solver, lines):
    x = _c(2, 5, 8, 6)
    k_src = x if lines is None else x[:, :, 2:6, :]
    flat = k_src.reshape(2, 5, -1)
    if solver == "svd":
        ref = torch.linalg.svd(flat, full_matrices=False)[0][..., :2]
    else:
        cov = flat @ flat.conj().transpose(1, 2) / flat.shape[-1]
        ref = torch.linalg.eigh(cov)[1][..., -2:]
    got = cn.fit_bases(x, 2, lines, solver)
    # a virtual coil is defined up to a unit factor: compare the projectors
    torch.testing.assert_close(
        got @ got.conj().transpose(1, 2), ref @ ref.conj().transpose(1, 2), atol=1e-4, rtol=1e-4
    )


def test_apply_bases_matches_bmm_complex_and_interleaved():
    x = _c(2, 5, 4, 3)
    b = _c(2, 5, 2, seed=1)
    ref = torch.bmm(b.conj().transpose(1, 2), x.reshape(2, 5, -1)).reshape(2, 2, 4, 3)
    torch.testing.assert_close(cn.apply_bases(x, b), ref)
    inter = torch.stack([x.real, x.imag], dim=2).flatten(1, 2)
    out = cn.apply_bases(inter, b)
    torch.testing.assert_close(torch.complex(out[:, 0::2], out[:, 1::2]), ref)


def test_mix_matches_einsum_shared_and_per_row():
    k = _c(3, 4, 5, 2)
    m = _c(4, 4, seed=2)
    torch.testing.assert_close(cn.mix(m, k), torch.einsum("ij,bjhw->bihw", m, k))
    mb = _c(3, 4, 4, seed=3)
    torch.testing.assert_close(cn.mix(mb, k), torch.einsum("bij,bjhw->bihw", mb, k))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
        ),
    ],
)
def test_lazy_conj_and_neg_bits_are_applied(device):
    # CUDA would read the raw memory and numpy refuses the bits; spectramr_io resolves them
    m, x = _c(4, 4, seed=2), _c(3, 4, 5, 2)
    ref = torch.einsum("ij,bjhw->bihw", m.conj().resolve_conj(), x.conj().resolve_conj())
    md, xd = m.to(device), x.to(device)
    torch.testing.assert_close(cn.mix(md.conj(), xd.conj()).cpu(), ref)
    real = x.real.contiguous()
    mr = _c(2, 2, seed=3)  # 4 interleaved real channels are 2 coils
    got = cn.mix(mr.to(device), torch._neg_view(real.to(device)))
    torch.testing.assert_close(got.cpu(), cn.mix(mr, -real))
    for maps, plain in (
        (xd.conj(), x.conj().resolve_conj()),
        (torch._neg_view(real.to(device)), -real),
    ):
        want = plain / torch.sqrt((plain.abs() ** 2).sum(1, keepdim=True) + 1e-8)
        torch.testing.assert_close(cn.unit_rss(maps, 1, 1e-8).cpu(), want)


def test_on_host_refuses_autograd_and_unsupported_dtype():
    assert cn.on_host(_c(2, 2))
    assert not cn.on_host(torch.randn(2, requires_grad=True))
    assert not cn.on_host(torch.zeros(2, dtype=torch.float16))
    assert cn.on_device(_c(2, 2)) and not cn.on_device(torch.zeros(2, dtype=torch.float16))


def test_unit_rss_and_mix_run_the_coil_ops_from_coil_basis(monkeypatch):
    from spectramr.infrastructure.physics.coil_basis import unit_coil_rss, whiten_coils

    seen = spy_ops(monkeypatch)
    k = _c(3, 4, 5, 2)
    m = _c(4, 4, seed=2)
    torch.testing.assert_close(whiten_coils(k, m), torch.einsum("ij,bjhw->bihw", m, k))
    maps = _c(2, 4, 3, 3)
    ref = maps / torch.sqrt((maps.abs() ** 2).sum(dim=-3, keepdim=True) + 1e-8)
    torch.testing.assert_close(unit_coil_rss(maps), ref)
    assert seen == [("coils:mix", "cpu"), ("coils:unit_rss", "cpu")]


def test_autograd_and_half_keep_the_torch_expression(monkeypatch):
    from spectramr.infrastructure.physics.coil_basis import unit_coil_rss, whiten_coils

    seen = spy_ops(monkeypatch)
    k = _c(2, 3, 4, 4).requires_grad_()
    whiten_coils(k, _c(3, 3, seed=1)).abs().sum().backward()
    unit_coil_rss(_c(2, 3, 4, 4).requires_grad_()).abs().sum().backward()
    unit_coil_rss(torch.rand(3, 4, 4, dtype=torch.float16), coil_dim=0)
    assert seen == [] and k.grad is not None


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cuda_coil_ops_are_sync_free_and_match_the_torch_expression(monkeypatch, dtype):
    from spectramr.infrastructure.physics.coil_basis import unit_coil_rss, whiten_coils

    k = _c(4, 8, 64, 48, dtype=dtype).cuda()
    m = _c(4, 8, 8, dtype=dtype, seed=4).cuda()
    inter = torch.stack([k.real, k.imag], dim=2).flatten(1, 2)
    seen = spy_ops(monkeypatch)
    whiten_coils(k, m), unit_coil_rss(k)  # warm-up: module load and NVRTC compile
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        mixed, mixed_inter, unit = whiten_coils(k, m), whiten_coils(inter, m), unit_coil_rss(k)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert {("coils:mix", "cuda"), ("coils:unit_rss", "cuda")} <= set(seen)
    tol = {"atol": 1e-5, "rtol": 1e-5} if dtype == torch.complex64 else {}
    torch.testing.assert_close(mixed, torch.einsum("bij,bjhw->bihw", m, k), **tol)
    torch.testing.assert_close(
        torch.complex(mixed_inter[:, 0::2], mixed_inter[:, 1::2]), mixed, **tol
    )
    ref = k / torch.sqrt((k.abs() ** 2).sum(dim=-3, keepdim=True) + 1e-8)
    torch.testing.assert_close(unit, ref, **tol)


def test_magnitude_is_torch_abs_bitwise():
    x = _c(5, 7, 9)
    assert torch.equal(cn.magnitude(x), x.abs())


@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32, torch.complex128])
def test_rss_matches_torch(dtype, keepdim):
    x = _c(4, 6, 8, dtype=dtype) if dtype.is_complex else torch.randn(4, 6, 8)
    ref = torch.sqrt(torch.sum(torch.abs(x) ** 2, dim=0, keepdim=keepdim))
    got = cn.rss(x, 0, keepdim)
    assert got.shape == ref.shape
    if dtype == torch.complex128:  # within 1 ulp
        torch.testing.assert_close(got, ref, rtol=2.3e-16, atol=0)
    else:
        assert torch.equal(got, ref)


@pytest.mark.parametrize("frac", [0.0, 1e-2, 0.3])
def test_sense_combine_within_two_ulp_of_torch(frac, monkeypatch):
    from spectramr.infrastructure.physics import coil_sensitivity as cs

    img, maps = _c(2, 4, 12, 10), _c(2, 4, 12, 10, seed=1)
    maps[0, :, :4] = 0
    ref = (img * maps.conj()).sum(1, keepdim=True) / cs.sense_denominator(maps, frac)
    calls = []
    real = cn.sense_combine
    monkeypatch.setattr(cn, "sense_combine", lambda *a: calls.append(1) or real(*a))
    got = cs.coil_combine_sense(img, maps, frac)
    assert calls and got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=3e-7, atol=1e-7)


def test_sense_combine_keeps_torch_for_autograd_and_given_denominator():
    from spectramr.infrastructure.physics import coil_sensitivity as cs

    img, maps = _c(1, 3, 6, 6), _c(1, 3, 6, 6, seed=1).requires_grad_()
    assert cs.coil_combine_sense(img, maps).requires_grad


def test_mask_covariance_matches_outer_mask():
    cov = _c(4, 4)
    keep = torch.tensor([True, False, True, True])
    ref = cov * (keep[:, None] & keep[None, :]).to(cov.real.dtype)
    assert torch.equal(cn.mask_covariance(cov, keep), ref)


def test_reductions_run_the_coil_ops_on_cpu(monkeypatch):
    seen = spy_ops(monkeypatch)
    x = _c(4, 6, 5)
    cn.rss(x, 0), cn.magnitude(x), cn.mask_covariance(_c(4, 4), torch.ones(4, dtype=torch.bool))
    assert seen == [("coils:rss", "cpu"), ("coils:magnitude", "cpu"), ("coils:mask_covariance", "cpu")]
    assert cn.reduces(_c(2, 2, dtype=torch.complex128))
    assert not cn.reduces(torch.zeros(2, dtype=torch.float16))
    assert not cn.reduces(torch.randn(2, requires_grad=True))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_cuda_reductions_are_sync_free_and_match_the_torch_expression(monkeypatch):
    x = _c(8, 64, 48).cuda()
    cov, keep = _c(8, 8, seed=2).cuda(), torch.arange(8) % 3 != 0
    real = x.real.contiguous()
    cn.rss(x, 0), cn.magnitude(x), cn.mask_covariance(cov, keep)  # warm-up
    seen = spy_ops(monkeypatch)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got_rss, got_real = cn.rss(x, 0), cn.rss(real, -2, keepdim=False)
        got_abs, got_cov = cn.magnitude(x), cn.mask_covariance(cov, keep)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    got_keep = cn.keep_subset(8, [5, 1], device="cuda")
    assert {n for n, d in seen if d == "cuda"} >= {
        "coils:rss",
        "coils:magnitude",
        "coils:mask_covariance",
        "coils:coil_subset_keep",
    }
    assert got_keep.is_cuda and got_keep.tolist() == cn.keep_subset(8, [5, 1]).tolist()
    tol = {"rtol": 1e-5, "atol": 1e-6}
    torch.testing.assert_close(got_rss, (x.abs() ** 2).sum(0, keepdim=True).sqrt(), **tol)
    torch.testing.assert_close(got_real, (real**2).sum(-2).sqrt(), **tol)
    torch.testing.assert_close(got_abs, x.abs(), **tol)
    k = keep.cuda()
    torch.testing.assert_close(got_cov, cov * (k[:, None] & k[None, :]), **tol)
    # lazy conj / neg bits: the kernels read raw memory
    plain = x.conj().resolve_conj()
    torch.testing.assert_close(cn.rss(x.conj(), 0), cn.rss(plain, 0), **tol)
    torch.testing.assert_close(cn.magnitude(torch._neg_view(x)), x.abs(), **tol)
    torch.testing.assert_close(cn.rss(torch._neg_view(real), 0), cn.rss(real, 0), **tol)
    torch.testing.assert_close(
        cn.mask_covariance(cov.conj(), keep), cn.mask_covariance(cov.conj().resolve_conj(), keep)
    )
    assert not cn.reduces(_c(2, 2, dtype=torch.complex128).cuda())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_sense_adjoint_runs_in_spectramr_io_and_matches_torch(monkeypatch):
    k, maps = _c(2, 8, 32, 24).cuda(), _c(2, 8, 32, 24, seed=1).cuda()
    img = ifft2c(k)
    ref = (img * maps.conj()).sum(1, keepdim=True)
    seen = spy_ops(monkeypatch)
    got = sense_adjoint(k, maps)
    assert seen.count(("coils:sense_combine", "cuda")) == 1
    assert got.shape == ref.shape
    assert torch.linalg.vector_norm(got - ref) <= 1e-6 * torch.linalg.vector_norm(ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("case", ["grad", "complex128", "broadcast"])
def test_cuda_sense_adjoint_keeps_torch_outside_the_op(monkeypatch, case):
    k, maps = _c(2, 4, 16, 16).cuda(), _c(2, 4, 16, 16, seed=1).cuda()
    if case == "grad":
        k = k.requires_grad_()
    elif case == "complex128":
        k, maps = k.to(torch.complex128), maps.to(torch.complex128)
    else:
        maps = maps[:1]
    seen = spy_ops(monkeypatch)
    got = sense_adjoint(k, maps)
    assert not [n for n, _ in seen if n == "coils:sense_combine"]
    assert got.requires_grad == (case == "grad")
