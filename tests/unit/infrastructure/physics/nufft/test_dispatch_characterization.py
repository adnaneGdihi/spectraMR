"""Native NUFFT against the torchkbnufft oracle: forward, adjoint, DCF and Toeplitz, CPU.

Measured 2026-12-18 (random and radial trajectories; 16x16 x1 coil, 24x16 x4 coils x2 batch,
64x48 x8 coils): forward 1.1-1.4e-3, adjoint 9.5e-4, DCF 3.1-4.4e-4, Toeplitz kernel 7.3-8.8e-4
and apply 4.5-5.7e-4, all relative to the peak. torchkbnufft's own error against the exact sum is
up to 1.2e-3, so the bound below is a few times that.
"""

from __future__ import annotations

import math

import pytest
import torch

from tests.utils.tkbn_oracle import require_tkbn, tkbn_adjoint, tkbn_dcf, tkbn_forward

pytest.importorskip("spectramr_io", reason="install the spectramr-io wheel")
tkbn = require_tkbn()

from spectramr.infrastructure.physics.nufft import dispatch  # noqa: E402

TOL = 2e-3
CASES = [((16, 16), 1, 1, 300), ((24, 16), 2, 4, 500), ((64, 48), 1, 8, 2000)]


def _traj(m: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return ((torch.rand(2, m, generator=g) * 2 - 1) * math.pi).to(torch.float32)


def _cplx(*shape: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.to(torch.complex128), b.to(torch.complex128)
    return float((a - b).abs().max() / b.abs().max())


@pytest.mark.differential
@pytest.mark.parametrize(("hw", "b", "c", "m"), CASES)
def test_forward_adjoint_and_dcf_agree_with_torchkbnufft(hw, b, c, m) -> None:
    k, x, y = _traj(m), _cplx(b, c, *hw), _cplx(b, c, m)
    assert _rel(dispatch.forward("native", x, k), tkbn_forward(x, k)) < TOL
    assert _rel(dispatch.adjoint("native", y, k, hw), tkbn_adjoint(y, k, hw)) < TOL
    got, ref = dispatch.dcf("native", k, hw), tkbn_dcf(k, hw)
    assert _rel(got, ref) < TOL
    assert float(got.sum() / ref.real.sum()) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.differential
@pytest.mark.parametrize(("hw", "b", "c", "m"), CASES)
def test_the_normal_operator_agrees_with_torchkbnufft_toeplitz(hw, b, c, m) -> None:
    k, x = _traj(m), _cplx(b, c, *hw)
    w = tkbn_dcf(k, hw).real.float().reshape(-1)
    ref = tkbn.ToepNufft()(x, tkbn.calc_toeplitz_kernel(k, list(hw), weights=w.reshape(1, -1)))
    assert _rel(dispatch.NormalOperator("native", k, hw, w)(x), ref) < TOL


@pytest.mark.parametrize(("hw", "b", "c", "m"), CASES)
def test_native_is_an_exact_adjoint_pair(hw, b, c, m) -> None:
    k, x, y = _traj(m), _cplx(b, c, *hw), _cplx(b, c, m)
    lhs = (dispatch.forward("native", x, k) * y.conj()).sum()
    rhs = (x * dispatch.adjoint("native", y, k, hw).conj()).sum()
    assert abs(lhs - rhs) / abs(lhs) < 1e-5


def test_native_differentiates_in_the_image_and_the_samples() -> None:
    k, hw = _traj(200), (16, 12)
    x = _cplx(1, 2, *hw).requires_grad_(True)
    y = _cplx(1, 2, 200).requires_grad_(True)
    (
        dispatch.forward("native", x, k).abs().sum()
        + dispatch.adjoint("native", y, k, hw).abs().sum()
    ).backward()
    assert x.grad is not None and y.grad is not None and torch.isfinite(x.grad).all()


def test_a_trajectory_that_needs_a_gradient_raises_instead_of_dropping_it() -> None:
    k = _traj(50).requires_grad_(True)
    with pytest.raises(NotImplementedError, match="no gradient with respect to traj"):
        dispatch.forward("native", _cplx(1, 1, 8, 8), k)
