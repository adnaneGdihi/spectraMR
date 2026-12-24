"""Autograd through the NUFFT owner: gradients equal the dense operator's, on CPU and on CUDA.

The reference is the exact dense NUDFT in complex128 differentiated by torch itself, so the test
checks the adjoint-as-backward against autograd, not against the code under test.
"""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("spectramr_io", reason="install the spectramr-io wheel")

from spectramr.core import native_extension
from spectramr.infrastructure.physics.nufft_ops import nufft2, nufft2_adjoint

HW = (12, 10)
M = 150
TOL = 1e-4  # of the reference gradient's peak; the kernel's own error is <= 3e-5
CUDA = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and hasattr(native_extension.spectramr_io, "nufft2d_cuda_init")
    ),
    reason="needs a CUDA device and the cuda wheel",
)


def _traj(*lead: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return ((torch.rand(*lead, 2, M, generator=g) * 2 - 1) * math.pi).to(torch.float32)


def _cplx(*shape: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _dense(k: torch.Tensor) -> torch.Tensor:
    """``(M, H*W)`` complex128 ``exp(-i k . (n - N/2))``."""
    h, w = HW
    n0 = torch.arange(h, dtype=torch.float64) - h // 2
    n1 = torch.arange(w, dtype=torch.float64) - w // 2
    k = k.double()
    ph = k[0][:, None, None] * n0[None, :, None] + k[1][:, None, None] * n1[None, None, :]
    return torch.polar(torch.ones_like(ph), -ph).reshape(M, h * w)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().cpu().to(torch.complex128), b.detach().to(torch.complex128)
    return float((a - b).abs().max() / b.abs().max())


def _grads(fn, *inputs: torch.Tensor, g: torch.Tensor) -> list[torch.Tensor]:
    leaves = [t.detach().clone().requires_grad_() for t in inputs]
    out = fn(*leaves)
    return list(torch.autograd.grad(out, leaves, grad_outputs=g.to(out.device, out.dtype)))


@pytest.mark.parametrize("norm", ["none", "ortho"])
def test_forward_gradient_is_the_dense_adjoint(norm) -> None:
    k, x, g = _traj(), _cplx(2, *HW), _cplx(2, M, seed=2)
    s = 1 / math.sqrt(HW[0] * HW[1]) if norm == "ortho" else 1.0
    a = _dense(k)
    (got,) = _grads(lambda t: nufft2(t, k, norm=norm), x, g=g)
    (ref,) = _grads(lambda t: s * (t.reshape(2, -1) @ a.T), x.to(torch.complex128), g=g)
    assert _rel(got, ref.reshape(2, *HW)) < TOL


@pytest.mark.parametrize("weighted", [False, True])
def test_adjoint_gradient_is_the_dense_forward(weighted) -> None:
    k, y, g = _traj(), _cplx(2, M), _cplx(2, *HW, seed=3)
    w = torch.rand(M) + 0.1 if weighted else None
    s = 1 / math.sqrt(HW[0] * HW[1])
    a = _dense(k)
    wd = torch.ones(M, dtype=torch.float64) if w is None else w.double()
    (got,) = _grads(lambda t: nufft2_adjoint(t, k, HW, norm="ortho", weights=w), y, g=g)
    (ref,) = _grads(lambda t: s * ((t * wd) @ a.conj()), y.to(torch.complex128), g=g.reshape(2, -1))
    assert _rel(got, ref) < TOL


def test_batched_trajectories_differentiate_per_item() -> None:
    k, x, g = _traj(3), _cplx(3, *HW), _cplx(3, M, seed=4)
    (got,) = _grads(lambda t: nufft2(t, k, norm="none"), x, g=g)
    for b in range(3):
        (one,) = _grads(lambda t, b=b: nufft2(t, k[b], norm="none"), x[b], g=g[b])
        assert torch.equal(got[b], one)


def test_a_differentiated_trajectory_raises() -> None:
    with pytest.raises(NotImplementedError, match="no gradient with respect to traj"):
        nufft2(_cplx(*HW), _traj().requires_grad_(), norm="none")


def test_differentiated_weights_raise() -> None:
    w = (torch.rand(M) + 0.1).requires_grad_()
    with pytest.raises(NotImplementedError, match="traj or weights"):
        nufft2_adjoint(_cplx(M), _traj(), HW, norm="none", weights=w)


def test_a_second_order_gradient_raises() -> None:
    x = _cplx(*HW).requires_grad_()
    y = nufft2(x, _traj(), norm="none")
    (gx,) = torch.autograd.grad(y.abs().pow(2).sum(), x, create_graph=True)
    with pytest.raises(RuntimeError, match=r"once_differentiable"):
        gx.abs().sum().backward()


def test_no_grad_input_builds_no_graph() -> None:
    assert nufft2(_cplx(*HW), _traj(), norm="none").grad_fn is None


@CUDA
@pytest.mark.parametrize("norm", ["none", "ortho"])
def test_cuda_gradients_match_native(norm) -> None:
    k, x, y = _traj(), _cplx(2, *HW), _cplx(2, M, seed=5)
    gy, gx = _cplx(2, M, seed=6), _cplx(2, *HW, seed=7)
    w = torch.rand(M) + 0.1
    kd, wd = k.cuda(), w.cuda()
    (f_ref,) = _grads(lambda t: nufft2(t, k, norm=norm), x, g=gy)
    (f_got,) = _grads(lambda t: nufft2(t, kd, norm=norm, backend="cuda"), x.cuda(), g=gy)
    (a_ref,) = _grads(lambda t: nufft2_adjoint(t, k, HW, norm=norm, weights=w), y, g=gx)
    (a_got,) = _grads(
        lambda t: nufft2_adjoint(t, kd, HW, norm=norm, weights=wd, backend="cuda"), y.cuda(), g=gx
    )
    assert _rel(f_got, f_ref) < 1e-5 and _rel(a_got, a_ref) < 1e-5


@CUDA
def test_cuda_backward_never_syncs_the_host() -> None:
    k, x = _traj().cuda(), _cplx(2, *HW).cuda().requires_grad_()
    nufft2(x, k, norm="ortho", backend="cuda").sum().abs().backward()  # warm: compile and plan
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        y = nufft2(x, k, norm="ortho", backend="cuda")
        torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y))
    finally:
        torch.cuda.set_sync_debug_mode("default")
