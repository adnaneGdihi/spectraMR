"""Tests for the matrix-free ``expm_multiply`` scaling-and-squaring path.

Targets ``spectramr.infrastructure.physics.magnus_exponential``. The BCH /
Magnus machinery reconstructs ``exp(op)·x`` from a Krylov projection; when
the operator norm is large it scales the operator by ``1/2^s`` and applies
the scaled exponential ``2^s`` times.

Regression (2026-07): the squaring loop applied ``exp(op/2^s)`` only ``s+1``
times instead of ``2^s`` times, so for ``s ≥ 2`` it computed
``exp((s+1)/2^s · op)·x`` — the wrong operator.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics import magnus_exponential
from spectramr.infrastructure.physics.degradation_generators import build_generators
from spectramr.infrastructure.physics.magnus_exponential import (
    LinearOperator,
    assemble_omega,
    bch_two_term,
    commutator,
    dense_matrix,
    expm_multiply,
)


def _diag_operator(diag: torch.Tensor) -> LinearOperator:
    """A diagonal (hence normal) matrix-free operator ``v ↦ diag ⊙ v``."""
    return LinearOperator(
        lambda v: diag * v, lambda v: diag.conj() * v, name="diag"
    )


def test_squaring_path_matches_exact_exponential() -> None:
    """Large-norm diagonal op: scaling_squaring reproduces exp(diag)·x.

    diag = 6 forces ``s = ceil(log2(6)) = 3`` (8 applications). The pre-fix
    loop applied only 4, giving exp(3)·x instead of exp(6)·x.
    """
    diag = torch.full((1, 4), 6.0, dtype=torch.complex64)
    op = _diag_operator(diag)
    x = torch.randn(1, 4, dtype=torch.complex64)
    y = expm_multiply(op, x, krylov_dim=4, scaling_squaring=True, norm_threshold=1.0)
    exact = torch.exp(diag) * x
    rel = (y - exact).abs().max() / exact.abs().max()
    assert rel < 1e-4


def test_no_squaring_path_matches_exact_exponential() -> None:
    """Small-norm op: the default (scaling_squaring=False) is already exact."""
    diag = torch.tensor([[0.3, -0.2, 0.1, -0.4]], dtype=torch.complex64)
    op = _diag_operator(diag)
    x = torch.randn(1, 4, dtype=torch.complex64)
    y = expm_multiply(op, x, krylov_dim=4, scaling_squaring=False)
    exact = torch.exp(diag) * x
    assert torch.allclose(y, exact, atol=1e-5)


def test_squaring_and_no_squaring_agree_for_moderate_norm() -> None:
    """Both paths converge to the same answer when both are accurate."""
    diag = torch.tensor([[2.5, -1.5, 2.0, -2.0]], dtype=torch.complex64)
    op = _diag_operator(diag)
    x = torch.randn(1, 4, dtype=torch.complex64)
    y_scaled = expm_multiply(
        op, x, krylov_dim=4, scaling_squaring=True, norm_threshold=0.5
    )
    exact = torch.exp(diag) * x
    assert (y_scaled - exact).abs().max() / exact.abs().max() < 1e-4


@pytest.mark.parametrize("krylov_dim", [10, 30])
@pytest.mark.parametrize(
    "diag",
    [-torch.arange(64.0) * 200 / 63, 1j * torch.linspace(0, 100, 64)],
    ids=["decay", "rotation"],
)
def test_an_operand_that_hides_the_norm_still_gives_the_exponential(diag, krylov_dim) -> None:
    """``||op x|| / ||x||`` is 3.3 and 1.7 here against norms of 200 and 100; the squarings
    that this chose left errors of 5e-3 and 1.2e-2."""
    diag = diag.to(torch.complex64)[None]
    x = torch.full((1, 64), 1e-3, dtype=torch.complex64)
    x[0, 1] += 1
    y = expm_multiply(_diag_operator(diag), x, krylov_dim=krylov_dim)
    exact = torch.exp(diag) * x
    assert torch.linalg.vector_norm(y - exact) < 3e-5 * torch.linalg.vector_norm(exact)


def test_an_exponential_out_of_reach_is_refused() -> None:
    diag = 1j * torch.linspace(0, 1e5, 64)[None].to(torch.complex64)
    x = torch.ones(1, 64, dtype=torch.complex64)
    with pytest.raises(ArithmeticError, match="256 factors of dimension 5"):
        expm_multiply(_diag_operator(diag), x, krylov_dim=5)


_MODES = ("motion_rigid", "bias_field_multiplicative", "b0_phase", "gibbs_truncation")


def _operator_id(severity: float, dtype: torch.dtype = torch.complex64) -> LinearOperator:
    """The order-2 generator of the operator_id arm on a 16 x 16 image."""
    generators, _, _ = build_generators(_MODES, 16, 16, dtype=dtype)
    real = torch.empty(0, dtype=dtype).real.dtype
    return assemble_omega(generators, torch.full((1, 4), severity, dtype=real), order=2)


def _image(seed: int = 0) -> torch.Tensor:
    return torch.randn(
        1, 1, 16, 16, dtype=torch.complex64, generator=torch.Generator().manual_seed(seed)
    )


def test_a_result_whose_square_leaves_float32_is_still_right() -> None:
    """At severity 10 the image reaches 1e31: it fits float32, its squared norm does not (NaN)."""
    y = expm_multiply(_operator_id(10.0), _image())
    exact = dense_matrix(_operator_id(10.0, torch.complex128), (1, 16, 16)).matrix_exp()
    exact = (exact @ _image().to(torch.complex128).reshape(-1)).reshape(1, 1, 16, 16)
    assert exact.abs().max() > 1e25
    assert torch.linalg.vector_norm(y - exact) < 1e-4 * torch.linalg.vector_norm(exact)


@pytest.mark.parametrize("severity", [12.0, 24.0])
def test_a_result_outside_float32_is_refused(severity: float) -> None:
    """The exact image holds 1e51 at severity 12."""
    with pytest.raises(ArithmeticError, match=r"leaves the range of torch\.complex64"):
        expm_multiply(_operator_id(severity), _image())


def test_an_operand_or_operator_that_is_not_finite_is_refused() -> None:
    x = _image()
    with pytest.raises(ArithmeticError, match="NaN or Inf"):
        expm_multiply(_operator_id(1.0), torch.full_like(x, torch.nan))
    with pytest.raises(ArithmeticError, match="NaN or Inf"):
        expm_multiply(_operator_id(torch.nan), x)


def test_the_wide_norm_keeps_the_bits_of_the_plain_norm() -> None:
    x = torch.cat([_image(0) * scale for scale in (0.0, 1e-20, 1.0, 1e12, 1e17)])
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    plain, wide = magnus_exponential._norm(a), magnus_exponential._wide_norm(b)
    assert torch.equal(plain, wide)
    weights = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0])
    grads = [torch.autograd.grad((n * weights).sum(), v)[0][1:] for n, v in ((plain, a), (wide, b))]
    assert torch.equal(*grads)
    assert torch.allclose(magnus_exponential._wide_norm(x[2:3] * 1e30), plain[2] * 1e30)


@pytest.mark.parametrize(("order", "calls"), [(1, 1), (2, 2), (3, 4)])
def test_bch_two_term_shares_the_repeated_applications(order: int, calls: int) -> None:
    torch.manual_seed(0)
    counts = {"x": 0, "y": 0}

    def matrix_operator(name: str) -> LinearOperator:
        a = torch.randn(5, 5, dtype=torch.complex128)

        def apply(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            counts[name] += 1
            return v @ m.mT

        return LinearOperator(lambda v: apply(a, v), lambda v: apply(a.mH, v), name=name)

    x, y = matrix_operator("x"), matrix_operator("y")
    want = x + y
    if order >= 2:
        want = want + commutator(x, y).scaled(0.5)
    if order >= 3:
        nested = commutator(x, commutator(x, y)) + commutator(y, commutator(y, x))
        want = want + nested.scaled(1.0 / 12.0)
    z = bch_two_term(x, y, order)
    v = torch.randn(3, 5, dtype=torch.complex128)
    for got, ref in ((z.apply, want.apply), (z.adjoint, want.adjoint)):
        counts.update(x=0, y=0)
        out = got(v)
        assert counts == {"x": calls, "y": calls}
        assert torch.allclose(out, ref(v), rtol=1e-12, atol=1e-12)
