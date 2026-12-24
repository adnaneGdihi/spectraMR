"""S4 physics checks on CPU, synthetic complex k-space: adjoint, projector, shared quadratic."""

import torch

from spectramr.core.metrics.unobservable_quadratic import (
    solve_quadratic,
    unobservable_quadratic,
)
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

B, C, H, W = 2, 3, 12, 10


def _c(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _problem():
    mask = torch.zeros(1, 1, H, W)
    mask[..., ::3] = 1.0  # phase-encode axis is the last dim
    maps = _c(B, C, H, W, seed=1)
    white = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    return white, mask


def test_the_forward_operator_passes_the_adjoint_dot_test():
    white, mask = _problem()
    x, y = _c(B, H, W, seed=2), _c(B, C, H, W, seed=3)
    ax = mask * fft2c(white * x[:, None])
    ahy = (white.conj() * ifft2c(mask * y)).sum(1)
    lhs = (ax.conj() * y).sum()
    rhs = (x.conj() * ahy).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-4)


def test_the_null_projector_is_idempotent_and_splits_the_energy():
    _, mask = _problem()
    x = _c(B, C, H, W, seed=4)

    def p_null(v):
        return ifft2c((1 - mask) * fft2c(v))

    assert torch.allclose(p_null(p_null(x)), p_null(x), atol=1e-5)
    parts = p_null(x).abs().pow(2).sum() + ifft2c(mask * fft2c(x)).abs().pow(2).sum()
    assert torch.allclose(parts, x.abs().pow(2).sum(), rtol=1e-4)


def test_the_quadratic_matches_a_dense_solve_and_shares_the_solve_with_stacked_rhs():
    white, mask = _problem()
    lam = torch.tensor([0.5, 2.0])
    u = _c(2, B, H, W, seed=5)
    quad, residual = solve_quadratic(u, white, mask, lam, 400)
    n = H * W
    eye = torch.eye(n, dtype=torch.complex64)
    for b in range(B):
        cols = []
        for j in range(n):
            e = eye[j].reshape(1, H, W)
            gj = (
                white[b : b + 1].conj() * ifft2c(mask * fft2c(white[b : b + 1] * e[:, None]))
            ).sum(1)
            cols.append(gj.reshape(n))
        gmat = torch.stack(cols, 1)
        for k in range(2):
            v = u[k, b].reshape(n)
            sol = torch.linalg.solve(gmat + lam[b] * eye, v)
            assert torch.allclose(quad[k, b], (v.conj() * sol).real.sum(), rtol=1e-3)
    assert torch.allclose(quad[1], unobservable_quadratic(u[1], white, mask, lam, 400))
    assert float(residual.max()) < 1e-3
