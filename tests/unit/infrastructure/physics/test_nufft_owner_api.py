"""The NUFFT owner API (``nufft2``, ``nufft2_adjoint``, ``nufft2_dcf``) on the Rust CPU back end.

Agreement is stated against an exact dense NUDFT (the reference, exempt from the owner rule) and
against ``torchkbnufft`` while it is still installed.
"""

from __future__ import annotations

import math

import pytest
import torch

from tests.utils.tkbn_oracle import require_tkbn

pytest.importorskip("spectramr_io", reason="install the spectramr-io wheel")

from spectramr.infrastructure.physics.nufft import _native_backend
from spectramr.infrastructure.physics.nufft_ops import (
    nufft2,
    nufft2_adjoint,
    nufft2_dcf,
)

EXACT_TOL = 1e-4  # of the exact sum's peak; measured <= 3e-5 (spectramr_io README)
TKBN_TOL = 2e-3  # of the peak: torchkbnufft's own error against the exact sum is up to 1.2e-3
ADJOINT_TOL = 1e-6  # measured 2.4e-7
HW = (16, 12)


def _traj(m: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return ((torch.rand(2, m, generator=g) * 2 - 1) * math.pi).to(torch.float32)


def _cplx(*shape: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _exact_matrix(k: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The dense ``(M, H*W)`` operator ``exp(-i k . (n - N/2))`` in complex128."""
    n0 = torch.arange(h, dtype=torch.float64) - h // 2
    n1 = torch.arange(w, dtype=torch.float64) - w // 2
    k = k.double()
    ph = k[0][:, None, None] * n0[None, :, None] + k[1][:, None, None] * n1[None, None, :]
    return torch.polar(torch.ones_like(ph), -ph).reshape(k.shape[1], h * w)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.to(torch.complex128) - b.to(torch.complex128)).abs().max() / b.abs().max())


def test_forward_and_adjoint_match_the_exact_nudft() -> None:
    x, k, y = _cplx(2, *HW, seed=1), _traj(200, 2), _cplx(2, 200, seed=3)
    a = _exact_matrix(k, *HW)
    want_f = x.reshape(2, -1).to(torch.complex128) @ a.T
    want_a = (y.to(torch.complex128) @ a.conj()).reshape(2, *HW)
    assert _rel(nufft2(x, k, norm="none"), want_f) <= EXACT_TOL
    assert _rel(nufft2_adjoint(y, k, HW, norm="none"), want_a) <= EXACT_TOL


def test_adjoint_dot_product_identity() -> None:
    x, k, y = _cplx(3, *HW, seed=4), _traj(300, 5), _cplx(3, 300, seed=6)
    for norm in ("none", "ortho"):
        ax = nufft2(x, k, norm=norm).reshape(-1).to(torch.complex128)
        ahy = nufft2_adjoint(y, k, HW, norm=norm).reshape(-1).to(torch.complex128)
        lhs = torch.vdot(ax, y.reshape(-1).to(torch.complex128))  # <Ax, y>
        rhs = torch.vdot(x.reshape(-1).to(torch.complex128), ahy)  # <x, A^H y>
        assert abs(lhs - rhs) / abs(lhs) <= ADJOINT_TOL


def test_weights_multiply_the_samples_before_the_adjoint() -> None:
    k, y = _traj(150, 7), _cplx(2, 150, seed=8)
    wt = torch.rand(150) + 0.5
    got = nufft2_adjoint(y, k, HW, norm="none", weights=wt)
    assert _rel(got, nufft2_adjoint(y * wt, k, HW, norm="none")) <= 1e-6


def test_ortho_scales_both_directions_by_one_over_sqrt_hw() -> None:
    x, k, y = _cplx(2, *HW, seed=9), _traj(100, 10), _cplx(2, 100, seed=11)
    s = 1.0 / math.sqrt(HW[0] * HW[1])
    assert _rel(nufft2(x, k, norm="ortho"), nufft2(x, k, norm="none") * s) <= 1e-6
    adj = nufft2_adjoint(y, k, HW, norm="none") * s
    assert _rel(nufft2_adjoint(y, k, HW, norm="ortho"), adj) <= 1e-6


def test_two_runs_are_bitwise_equal_at_any_thread_count() -> None:
    x, k, y = _cplx(2, 64, 60, seed=12), _traj(30_000, 13), _cplx(2, 30_000, seed=14)
    wt = torch.rand(30_000)
    a, b = nufft2(x, k, norm="none"), nufft2(x, k, norm="none")
    ja = nufft2_adjoint(y, k, (64, 60), norm="none", weights=wt)
    jb = nufft2_adjoint(y, k, (64, 60), norm="none", weights=wt)
    assert a.numpy().tobytes() == b.numpy().tobytes()
    assert ja.numpy().tobytes() == jb.numpy().tobytes()
    for threads in (1, 4):
        f, adj = torch.empty_like(a), torch.empty_like(ja)
        _native_backend.forward(x, k, f, threads=threads)
        _native_backend.adjoint(y, k, adj, wt, threads=threads)
        assert f.numpy().tobytes() == a.numpy().tobytes()
        assert adj.numpy().tobytes() == ja.numpy().tobytes()


def test_batched_trajectories_equal_one_call_per_item() -> None:
    x, ks = _cplx(3, 2, *HW, seed=15), torch.stack([_traj(80, s) for s in (16, 17, 18)])
    y = nufft2(x, ks, norm="none")
    assert y.shape == (3, 2, 80)
    for b in range(3):
        assert torch.equal(y[b], nufft2(x[b], ks[b], norm="none"))
    assert nufft2_adjoint(y, ks, HW, norm="none").shape == (3, 2, *HW)
    with pytest.raises(ValueError, match="leading axis is B=3"):
        nufft2(x[:2], ks, norm="none")


@pytest.mark.differential
def test_agrees_with_torchkbnufft_within_its_own_error() -> None:
    tkbn = require_tkbn()
    x, k, y = _cplx(1, 4, 32, 28, seed=19), _traj(500, 20), _cplx(1, 4, 500, seed=21)
    want_f = tkbn.KbNufft(im_size=(32, 28))(x, k)
    want_a = tkbn.KbNufftAdjoint(im_size=(32, 28))(y, k)
    assert _rel(nufft2(x[0], k, norm="none"), want_f[0]) <= TKBN_TOL
    assert _rel(nufft2_adjoint(y[0], k, (32, 28), norm="none"), want_a[0]) <= TKBN_TOL


@pytest.mark.differential
def test_dcf_matches_torchkbnufft_per_sample() -> None:
    tkbn = require_tkbn()
    from spectramr.infrastructure.physics.trajectories import TrajectoryFactory

    k, _ = TrajectoryFactory.get_spiral_trajectory((32, 28), num_arms=4, num_turns=2.0)
    k = k.to(torch.float32)
    want = tkbn.calc_density_compensation_function(ktraj=k, im_size=(32, 28), num_iterations=10)
    got = nufft2_dcf(k, (32, 28))
    assert got.dtype == torch.float32 and got.shape == (k.shape[1],)
    assert float((got / want.reshape(-1) - 1).abs().max()) <= TKBN_TOL


def test_out_of_range_trajectory_raises_from_the_kernel() -> None:
    with pytest.raises(ValueError, match="finite angle"):
        nufft2(_cplx(*HW), 4.0 * _traj(9), norm="none")
