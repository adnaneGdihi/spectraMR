"""Physics tests for the shared CG data-consistency primitive (SOTA plan T1).

``cg_data_consistency`` solves the Tikhonov normal equations

    (Aᴴ A + λ I) x = Aᴴ y + λ x₀

by conjugate gradient, initialised at ``x₀``. It is the shared k-space
data-consistency solver consumed by DDS / SSDU / EI / Ambient (extracted and
generalised from the inline ``DDSSampler._cg_solve``). The generalisation over
the inline version: it accepts arbitrary linear ``forward_op``/``adjoint_op``
callables AND uses the Hermitian inner product so it is correct on COMPLEX
k-space (the inline ``(r*r).sum()`` is wrong for complex tensors).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.infrastructure.physics.tangent_cg import cg_data_consistency  # noqa: E402


def test_cg_identity_operator_matches_closed_form() -> None:
    """A = I ⇒ (1+λ)x = y + λx₀ ⇒ x = (y + λx₀)/(1+λ)."""
    torch.manual_seed(0)
    y = torch.randn(3, 1, 8, 8)
    x0 = torch.randn(3, 1, 8, 8)
    lam = 0.3
    ident = lambda t: t  # noqa: E731
    out = cg_data_consistency(x0, ident, ident, y, n_iter=20, lam=lam)
    expected = (y + lam * x0) / (1.0 + lam)
    assert torch.allclose(out, expected, atol=1e-5)


def test_cg_diagonal_operator_matches_closed_form() -> None:
    """A = diag(d) ⇒ x = (d·y + λx₀)/(d² + λ) elementwise."""
    torch.manual_seed(1)
    d = torch.rand(1, 1, 8, 8) + 0.5  # strictly positive, well-conditioned
    y = torch.randn(2, 1, 8, 8)
    x0 = torch.randn(2, 1, 8, 8)
    lam = 0.1
    fwd = lambda t: d * t  # noqa: E731
    adj = lambda t: d * t  # noqa: E731  (real diagonal is self-adjoint)
    out = cg_data_consistency(x0, fwd, adj, y, n_iter=30, lam=lam)
    expected = (d * y + lam * x0) / (d * d + lam)
    assert torch.allclose(out, expected, atol=1e-5)


def test_cg_solves_dense_least_squares_against_direct_solve() -> None:
    """For a dense operator, CG must match torch.linalg.solve on the normal equations."""
    torch.manual_seed(2)
    n = 12
    A = torch.randn(n, n)
    y = torch.randn(n, 1)
    x0 = torch.zeros(n, 1)
    lam = 0.05
    fwd = lambda t: A @ t  # noqa: E731
    adj = lambda t: A.T @ t  # noqa: E731
    # AᵀA from a random Gaussian A is ill-conditioned (cond ~1e3), so CG needs
    # more than n iterations in floating point to converge; the budget here is
    # about convergence, not correctness (the closed-form tests pin correctness).
    out = cg_data_consistency(x0, fwd, adj, y, n_iter=200, lam=lam, tol=1e-12)
    normal = A.T @ A + lam * torch.eye(n)
    rhs = A.T @ y + lam * x0
    expected = torch.linalg.solve(normal, rhs)
    assert torch.allclose(out, expected, atol=1e-4)


def test_cg_complex_kspace_operator_converges() -> None:
    """Complex operator: CG must use the Hermitian inner product and converge.

    A real-only inner product (``(r*r).sum()``) diverges or stalls on complex
    data; this guards the generalisation over the inline DDS solver.
    """
    torch.manual_seed(3)
    n = 10
    Ar = torch.randn(n, n)
    Ai = torch.randn(n, n)
    A = torch.complex(Ar, Ai)
    y = torch.complex(torch.randn(n, 1), torch.randn(n, 1))
    x0 = torch.zeros(n, 1, dtype=torch.complex64)
    lam = 0.1
    fwd = lambda t: A @ t  # noqa: E731
    adj = lambda t: A.conj().T @ t  # noqa: E731  (Hermitian adjoint)
    out = cg_data_consistency(x0, fwd, adj, y, n_iter=2 * n, lam=lam, tol=1e-10)
    normal = A.conj().T @ A + lam * torch.eye(n, dtype=torch.complex64)
    rhs = A.conj().T @ y + lam * x0
    expected = torch.linalg.solve(normal, rhs)
    assert torch.allclose(out, expected, atol=1e-3)


def test_cg_rejects_nonpositive_iterations() -> None:
    """n_iter <= 0 is a contract violation, not a silent no-op."""
    ident = lambda t: t  # noqa: E731
    with pytest.raises(ValueError):
        cg_data_consistency(
            torch.zeros(1, 1, 4, 4), ident, ident, torch.zeros(1, 1, 4, 4), n_iter=0
        )


def _complex_system(seed: int, batch: int = 3, n: int = 6):
    torch.manual_seed(seed)
    a = torch.complex(torch.randn(batch, n, n), torch.randn(batch, n, n))
    x0 = torch.complex(torch.randn(batch, n, 1), torch.randn(batch, n, 1))
    y = torch.complex(torch.randn(batch, n, 1), torch.randn(batch, n, 1))
    return a, x0, y


def test_per_sample_gives_each_sample_its_own_solve() -> None:
    """A batch-wide step size made one sample's answer depend on the rest of its batch."""
    a, x0, y = _complex_system(4)
    fwd = lambda t: a[: t.shape[0]] @ t  # noqa: E731
    adj = lambda t: a[: t.shape[0]].mH @ t  # noqa: E731
    batched = cg_data_consistency(x0, fwd, adj, y, n_iter=3, lam=0.1, tol=None, per_sample=True)
    for i in range(3):
        alone = cg_data_consistency(
            x0[i : i + 1],
            lambda t, i=i: a[i] @ t,
            lambda t, i=i: a[i].mH @ t,
            y[i : i + 1],
            n_iter=3,
            lam=0.1,
            tol=None,
            per_sample=True,
        )
        torch.testing.assert_close(batched[i : i + 1], alone, rtol=1e-5, atol=1e-6)
    shared = cg_data_consistency(x0, fwd, adj, y, n_iter=3, lam=0.1, tol=None)
    assert not torch.allclose(shared, batched)


def test_tol_none_runs_on_meta_with_no_host_sync() -> None:
    """``rs_old <= tol2`` is a Python bool of a tensor: a host sync, and an error on meta."""
    x0 = torch.zeros(2, 1, 4, 4, device="meta")
    ident = lambda t: t  # noqa: E731
    out = cg_data_consistency(x0, ident, ident, x0, n_iter=3, tol=None, per_sample=True)
    assert out.device.type == "meta" and out.shape == x0.shape


def test_a_tensor_lambda_receives_a_gradient() -> None:
    a, x0, y = _complex_system(5)
    lam = torch.tensor(0.2, requires_grad=True)
    out = cg_data_consistency(
        x0, lambda t: a @ t, lambda t: a.mH @ t, y, n_iter=4, lam=lam, tol=None, per_sample=True
    )
    out.abs().sum().backward()
    assert lam.grad is not None and torch.isfinite(lam.grad) and lam.grad != 0


def test_per_sample_with_a_tolerance_raises() -> None:
    ident = lambda t: t  # noqa: E731
    with pytest.raises(ValueError, match="pass tol=None"):
        cg_data_consistency(
            torch.zeros(2, 1, 4, 4), ident, ident, torch.zeros(2, 1, 4, 4), per_sample=True
        )


def _pre_change_cg(x0, forward_op, adjoint_op, y, *, n_iter, lam, tol):
    """The loop as it stood before ``per_sample``/``tol=None``, kept as the bit-for-bit oracle."""

    def inner(u, v):
        s = (u.conj() * v if torch.is_complex(u) else u * v).sum()
        return s.real if torch.is_complex(s) else s

    def normal(v):
        return adjoint_op(forward_op(v)) + lam * v

    rhs = adjoint_op(y) + lam * x0
    x = x0.clone()
    r = rhs - normal(x)
    p = r.clone()
    rs_old = inner(r, r)
    for _ in range(n_iter):
        if rs_old <= tol * tol:
            break
        ap = normal(p)
        alpha = rs_old / inner(p, ap).clamp_min(1e-12)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = inner(r, r)
        p = r + (rs_new / rs_old.clamp_min(1e-12)) * p
        rs_old = rs_new
    return x


@pytest.mark.parametrize("tol", [1e-6, 1e-1])
def test_the_defaults_reproduce_the_previous_solver_bit_for_bit(tol: float) -> None:
    """DDS, SSDU, EI and Ambient call with the defaults; their outputs must not move."""
    a, x0, y = _complex_system(6)
    fwd = lambda t: a @ t  # noqa: E731
    adj = lambda t: a.mH @ t  # noqa: E731
    new = cg_data_consistency(x0, fwd, adj, y, n_iter=7, lam=0.05, tol=tol)
    old = _pre_change_cg(x0, fwd, adj, y, n_iter=7, lam=0.05, tol=tol)
    assert torch.equal(new, old)


def _modl_shaped_system(full: bool = False):
    """The MoDL call: ``z`` ``[B, 1, H, W]`` complex, ``A = M F S`` with unit-RSS maps."""
    from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator

    torch.manual_seed(7)
    b, c, h = 2, 4, 16
    maps = torch.randn(b, c, h, h, dtype=torch.complex64)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    plane = torch.ones(b, 1, h, h)
    if not full:
        plane = torch.zeros(b, 1, h, h)
        plane[..., ::3] = 1
        plane[..., 6:10] = 1
    op = MulticoilEIOperator(maps, plane, where="test")
    z = torch.randn(b, 1, h, h, dtype=torch.complex64)
    y = op.forward(torch.randn(b, 1, h, h, dtype=torch.complex64))
    return op, z, y


@pytest.mark.parametrize("scale", [1e-8, 1e-4, 1.0, 1e4])
def test_per_sample_cg_is_scale_equivariant(scale: float) -> None:
    """CG is linear: an absolute floor on the step denominators broke this at small scale."""
    op, z, y = _modl_shaped_system()
    kw = {"n_iter": 10, "lam": 0.05, "tol": None, "per_sample": True}
    ref = cg_data_consistency(z, op.forward, op.adjoint, y, **kw)
    out = cg_data_consistency(z * scale, op.forward, op.adjoint, y * scale, **kw) / scale
    assert float((out - ref).norm() / ref.norm()) < 1e-5


@pytest.mark.parametrize("case", ["all_zero", "converged"])
def test_per_sample_cg_stays_finite_on_a_zero_residual(case: str) -> None:
    """An exactly zero step denominator means a finished sample: step 0, finite gradients."""
    op, z, y = _modl_shaped_system(full=case == "converged")
    if case == "all_zero":
        z, y = torch.zeros_like(z), torch.zeros_like(y)
    z = z.clone().requires_grad_(True)
    lam = torch.tensor(0.05, requires_grad=True)
    out = cg_data_consistency(
        z, op.forward, op.adjoint, y, n_iter=6, lam=lam, tol=None, per_sample=True
    )
    out.abs().pow(2).sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(z.grad).all()
    assert torch.isfinite(lam.grad)
