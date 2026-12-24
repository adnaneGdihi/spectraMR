"""``hermitian_eigh``: spectramr_io's ``linalg:eigh`` against ``torch.linalg.eigh``."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.native_linalg import hermitian_eigh
from tests.unit.infrastructure.physics._sio_spy import spy_ops


def _gram(*lead: int, n: int, dtype: torch.dtype, device: str = "cpu") -> torch.Tensor:
    g = torch.randn(*lead, n, n + 2, dtype=dtype, generator=torch.Generator().manual_seed(n))
    g = g.to(device)
    return g @ g.conj().transpose(-2, -1)


def _projectors(v: torch.Tensor) -> torch.Tensor:
    return v.unsqueeze(-1) * v.conj().unsqueeze(-2)  # per column: v_j v_j^H


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("n", [1, 4, 9])
def test_matches_torch_eigh_up_to_phase(monkeypatch, dtype, n):
    a = _gram(3, 5, n=n, dtype=dtype)
    seen = spy_ops(monkeypatch)
    w, v = hermitian_eigh(a)
    assert seen == [("linalg:eigh", "cpu")]
    ref_w, ref_v = torch.linalg.eigh(a)
    tol = 2e-5 if dtype == torch.complex64 else 1e-12
    scale = ref_w.abs().amax(-1, keepdim=True)
    assert w.dtype == ref_w.dtype and v.dtype == ref_v.dtype and v.shape == ref_v.shape
    torch.testing.assert_close(w / scale, ref_w / scale, atol=tol, rtol=0)
    pv, pr = _projectors(v.transpose(-2, -1)), _projectors(ref_v.transpose(-2, -1))
    torch.testing.assert_close(pv, pr, atol=100 * tol, rtol=0)
    # the phase convention: each eigenvector's largest-magnitude component is real and positive
    top = v.abs().argmax(-2, keepdim=True)
    lead = v.gather(-2, top)
    assert (lead.imag.abs() <= 1e-6).all() and (lead.real > 0).all()


def test_autograd_keeps_torch_eigh(monkeypatch):
    seen = spy_ops(monkeypatch)
    a = _gram(2, n=3, dtype=torch.complex128).requires_grad_()
    w, _ = hermitian_eigh(a)
    w.sum().backward()
    assert seen == [] and a.grad is not None


def test_requires_grad_under_no_grad_runs_the_op(monkeypatch):
    seen = spy_ops(monkeypatch)
    a = _gram(2, n=3, dtype=torch.complex128).requires_grad_()
    with torch.no_grad():
        hermitian_eigh(a)
    assert seen == [("linalg:eigh", "cpu")]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cuda_is_sync_free_and_matches_cpu(monkeypatch, dtype):
    a = _gram(4096, n=8, dtype=dtype, device="cuda")
    seen = spy_ops(monkeypatch)
    hermitian_eigh(a)  # warm-up: module load and NVRTC compile
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        w, v = hermitian_eigh(a)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert ("linalg:eigh", "cuda") in seen
    ref_w, ref_v = torch.linalg.eigh(a.cpu())
    tol = 2e-5 if dtype == torch.complex64 else 1e-12
    scale = ref_w.abs().amax(-1, keepdim=True)
    torch.testing.assert_close(w.cpu() / scale, ref_w / scale, atol=tol, rtol=0)
    pv, pr = _projectors(v.cpu().transpose(-2, -1)), _projectors(ref_v.transpose(-2, -1))
    torch.testing.assert_close(pv, pr, atol=2e-3 if dtype == torch.complex64 else 1e-10, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("lead", [(), (2, 3)])
def test_cuda_complex64_above_32_runs_the_op(monkeypatch, lead):
    a = _gram(*lead, n=48, dtype=torch.complex64, device="cuda")
    seen = spy_ops(monkeypatch)
    w, v = hermitian_eigh(a)
    assert seen == [("linalg:eigh", "cuda")]
    assert v.shape == a.shape and w.shape == a.shape[:-1]
    ref_w = torch.linalg.eigvalsh(a.cpu().to(torch.complex128)).float()
    scale = ref_w.abs().amax(-1, keepdim=True)
    torch.testing.assert_close(w.cpu() / scale, ref_w / scale, atol=2e-5, rtol=0)
    residual = a @ v - v * w.unsqueeze(-2)
    assert (residual.abs().cpu() / scale.unsqueeze(-1)).max() < 1e-4
    eye = torch.eye(48, dtype=v.dtype, device=v.device).expand_as(a)
    torch.testing.assert_close(v.conj().transpose(-2, -1) @ v, eye, atol=1e-4, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_cuda_complex128_above_32_keeps_torch_eigh(monkeypatch):
    seen = spy_ops(monkeypatch)
    w, _ = hermitian_eigh(_gram(2, n=33, dtype=torch.complex128, device="cuda"))
    assert seen == [] and w.device.type == "cuda"


def test_cpu_above_the_cuda_kernel_size_still_runs_the_op(monkeypatch):
    from spectramr.infrastructure.physics.native_linalg import _hermitian

    seen = spy_ops(monkeypatch)
    hermitian_eigh(_gram(n=_hermitian.CUDA_MAX_N + 1, dtype=torch.complex64))
    assert seen == [("linalg:eigh", "cpu")]
