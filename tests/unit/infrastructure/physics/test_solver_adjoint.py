"""The layer's gradient against finite differences, for every solver declared differentiable."""

from __future__ import annotations

import logging
import math

import pytest
import torch
from spectramr_io import solvers

from spectramr.infrastructure.physics import solver_adjoint
from spectramr.infrastructure.physics.solver_adjoint import Problem, Solve, truncation_error
from spectramr.infrastructure.physics.solver_layer import MuSpec, solver_layer
from spectramr.infrastructure.physics.solver_positions import solver_facts
from tests.unit.infrastructure.physics._solver_problems import (
    CARTESIAN,
    DEVICES,
    DIFFERENTIABLE,
    H,
    W,
    lines,
    noise,
    problem,
    split,
)

MU = 0.1


def _inner(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.to(torch.complex128).conj() * b.to(torch.complex128)).real.sum().item()


def test_the_list_is_complete() -> None:
    metas = {m: solvers.solver_meta(m) for m in solvers.list_solvers()}
    assert set(DIFFERENTIABLE) == {m for m, k in metas.items() if solver_facts(k).differentiable}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", DIFFERENTIABLE)
def test_the_image_gradient(method: str, device: str) -> None:
    """The image is affine in the reference, so a difference of any size is the derivative."""
    params, call = split(problem(method, device))
    layer = solver_layer(method, params=params, mu=MuSpec(MU))
    image = call.pop("image").requires_grad_()
    out = layer(image=image, **call)
    v, d = noise(*out.shape, seed=8).to(device), noise(*out.shape, seed=9).to(device)
    out.backward(v)
    moved = layer(image=image.detach() + d, **call) - layer(image=image.detach() - d, **call)
    assert _inner(image.grad, d) == pytest.approx(_inner(v, moved) / 2, rel=2e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", DIFFERENTIABLE)
def test_the_gradient_of_a_learned_mu(method: str, device: str) -> None:
    params, call = split(problem(method, device))
    layer = solver_layer(method, params=params, mu=MuSpec(MU, learnable=True)).to(device)
    out = layer(**call)
    v = noise(*out.shape, seed=8).to(device)
    out.backward(v)

    def loss(log_mu: float) -> float:
        fixed = solver_layer(method, params=params, mu=MuSpec(math.exp(log_mu)))
        return _inner(v, fixed(**call))

    def slope(h: float) -> float:
        return (loss(math.log(MU) + h) - loss(math.log(MU) - h)) / (2 * h)

    # Richardson: the error of the two differences is of fourth order.
    assert layer.log_mu.grad.item() == pytest.approx((4 * slope(0.1) - slope(0.2)) / 3, rel=5e-3)  # ty: ignore[missing-union-attribute]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("method", CARTESIAN)
def test_the_kspace_gradient(method: str, weighted: bool, device: str) -> None:
    params, call = split(problem(method, device))
    if weighted:
        g = torch.Generator().manual_seed(11)
        call["arrays"] = {"weights": (0.5 + torch.rand(2, H, W, generator=g)).to(device)}
    layer = solver_layer(method, params=params, mu=MuSpec(MU))
    kspace = call.pop("kspace").requires_grad_()
    out = layer(kspace, **call)
    v, d = noise(*out.shape, seed=8).to(device), noise(*kspace.shape, seed=9).to(device)
    out.backward(v)
    moved = layer(kspace.detach() + d, **call) - layer(kspace.detach() - d, **call)
    assert _inner(kspace.grad, d) == pytest.approx(_inner(v, moved) / 2, rel=2e-3)


def test_kt_blast_would_have_a_wrong_gradient() -> None:
    """Planted: its reference also sets the prior, so the image is not affine in it. The formula
    applied to it regardless misses the finite difference, and the layer refuses."""
    frames = 5
    maps = problem("cg_sense", "cpu")["maps"][:1]
    mask = torch.stack([torch.roll(lines()[0, 0], t, -1) for t in range(frames)])[None]
    kspace = noise(1, frames, 4, H, W, seed=4) * mask[:, :, None]
    training = noise(1, frames, H, W, seed=6)
    image = noise(1, frames, H, W, seed=3).requires_grad_()
    params = {"mu": 0.5, "max_iter": 300}
    call = {"mask": mask, "maps": maps[:, None], "arrays": {"training": training}}

    raw = Problem("kt_blast", params, starts=False, map_sets=False, names=("training",), said=set())
    out = Solve.apply(raw, None, image, kspace, mask, maps[:, None], training)
    v, d = noise(*out.shape, seed=8), noise(*out.shape, seed=9)
    out.backward(v)
    layer, h = solver_layer("kt_blast", params=params), 1e-2
    with torch.no_grad():
        up, down = (layer(kspace, image + s * h * d, **call) for s in (1, -1))
    slope = _inner(v, up - down) / (2 * h)
    assert abs(_inner(image.grad, d) - slope) > 0.1 * abs(slope)  # ty: ignore[invalid-argument-type]

    with pytest.raises(RuntimeError, match="no exact gradient"):
        layer(kspace, image, **call)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [1e-12, 1e8])
def test_the_gradient_scales_with_the_loss(size: float, device: str) -> None:
    params, call = split(problem("cg_sense", device))
    layer = solver_layer("cg_sense", params=params, mu=MuSpec(MU, learnable=True)).to(device)
    v = noise(2, H, W, seed=8).to(device)
    grads = []
    for scale in (1.0, size):
        image = call["image"].clone().requires_grad_()
        layer.log_mu.grad = None  # ty: ignore[invalid-assignment]
        layer(**{**call, "image": image}).backward(v * scale)
        grads.append((image.grad / scale, layer.log_mu.grad / scale))  # ty: ignore[missing-union-attribute, unsupported-operator]
    torch.testing.assert_close(grads[1][0], grads[0][0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(grads[1][1], grads[0][1], rtol=1e-3, atol=0)


def test_items_without_a_gradient_and_an_overflowed_loss() -> None:
    params, call = split(problem("cg_sense", "cpu"))
    layer = solver_layer("cg_sense", params=params, mu=MuSpec(MU))
    for bad, check in ((0.0, lambda g: (g == 0).all()), (math.inf, lambda g: g.isnan().all())):
        image = call["image"].clone().requires_grad_()
        v = noise(2, H, W, seed=8)
        v[0] = complex(bad, 0)  # ty: ignore[invalid-assignment]
        layer(**{**call, "image": image}).backward(v)
        assert check(image.grad[0])
        assert image.grad[1].isfinite().all()
        assert image.grad[1].abs().max() > 0


def test_a_short_solve_has_the_error_the_estimate_states() -> None:
    """Planted: five iterations miss the gradient by far more than the converged solve does."""
    _, call = split(problem("cg_sense", "cpu"))
    v = noise(2, H, W, seed=8)
    grads = {}
    for k in (5, 10, 300):
        layer = solver_layer("cg_sense", params={"max_iter": k, "tol": 0.0}, mu=MuSpec(0.05))
        image = call["image"].clone().requires_grad_()
        layer(**{**call, "image": image}).backward(v)
        grads[k] = image.grad
    norm = torch.linalg.vector_norm
    errors = {k: (norm(grads[k] - grads[300]) / norm(grads[300])).item() for k in (5, 10)}
    assert errors[5] > 1e-3 > 1e-6
    assert errors[10] < errors[5]
    for k, error in errors.items():
        assert error <= truncation_error(0.05, {"max_iter": k})


def test_the_estimate_of_a_sweep_method_is_its_own() -> None:
    params = {"max_iter": 40, "relaxation": 1.0}
    assert truncation_error(0.01, params, sweeps=True) > 100 * truncation_error(0.01, params)


def test_each_quality_warning_is_said_once(caplog: pytest.LogCaptureFixture) -> None:
    log = logging.getLogger("spectramr_io.solvers.quality")
    said: set = set()
    with caplog.at_level(logging.WARNING, logger=log.name):
        for _ in range(3):
            with solver_adjoint._said_once(said):
                log.warning("%s: %s=%g", "cg_sense", "g_factor_p95", 5.0)
        log.warning("outside")
    assert len(caplog.records) == 2
    assert not log.filters
