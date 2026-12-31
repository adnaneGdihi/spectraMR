"""The solver layer: what it refuses, its conventions against spectraMR's operator, its precision."""

from __future__ import annotations

import inspect
import logging

import pytest
import torch
from spectramr_io import solvers

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.fft_ops import fft2c, sense_adjoint, sense_forward
from spectramr.infrastructure.physics.solver_layer import MuSpec, SolverLayer, solver_layer
from spectramr.infrastructure.physics.tangent_cg import cg_data_consistency
from spectramr.models.physics_modules import is_physics_module
from tests.unit.infrastructure.physics._solver_problems import (
    CARTESIAN,
    DEVICES,
    B,
    H,
    W,
    noise,
    problem,
    split,
)


def test_the_agreed_signatures() -> None:
    assert list(inspect.signature(solver_layer).parameters) == ["method", "params", "mu"]
    call = inspect.signature(SolverLayer.forward).parameters
    assert list(call) == ["self", "kspace", "image", "mask", "maps", "arrays"]
    assert MuSpec(0.05).learnable is False


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", CARTESIAN)
def test_it_solves_the_problem_of_our_operator(method: str, device: str) -> None:
    """Same centring, coil axis and scale as ``sense_forward``: the optimum of one is the other's."""
    params, call = split(problem(method, device))
    out = solver_layer(method, params=params, mu=MuSpec(0.1))(**call)
    maps, mask = call["maps"].to(torch.complex128), call["mask"].double()
    want = cg_data_consistency(
        call["image"][:, None].to(torch.complex128),
        lambda x: sense_forward(x, maps, mask),
        lambda k: sense_adjoint(k, maps, mask),
        call["kspace"].to(torch.complex128),
        n_iter=500,
        lam=0.1,
        tol=None,
        per_sample=True,
    )[:, 0]
    assert torch.linalg.vector_norm(out - want) < 1e-4 * torch.linalg.vector_norm(want)


def test_a_full_mask_returns_the_image_fft2c_measured() -> None:
    truth = noise(B, H, W, seed=3)
    kspace = fft2c(truth[:, None])
    ones = torch.ones(1, 1, H, W)
    layer = solver_layer("cg_sense", mu=MuSpec(1e-6))
    out = layer(kspace, torch.zeros_like(truth), mask=ones, maps=ones.to(torch.complex64))
    torch.testing.assert_close(out, truth, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_autocast_does_not_lower_the_precision(device: str) -> None:
    params, call = split(problem("cg_sense", device))
    layer = solver_layer("cg_sense", params=params, mu=MuSpec(0.1, learnable=True)).to(device)
    results = []
    for enabled in (False, True):
        image = call["image"].clone().requires_grad_()
        kspace = call["kspace"].clone().requires_grad_()
        layer.log_mu.grad = None  # ty: ignore[invalid-assignment]
        dtype = torch.float16 if device == "cuda" else torch.bfloat16
        with torch.autocast(device, dtype=dtype, enabled=enabled):
            out = layer(**{**call, "image": image, "kspace": kspace})
            out.backward(noise(B, H, W, seed=8).to(device))
        results.append((out.detach(), image.grad, kspace.grad, layer.log_mu.grad.clone()))  # ty: ignore[missing-attribute, missing-union-attribute]
    for plain, cast in zip(*results, strict=True):
        assert cast.dtype == plain.dtype
        torch.testing.assert_close(cast, plain, rtol=1e-6, atol=1e-6)


def test_mu_is_one_positive_physics_parameter() -> None:
    layer = solver_layer("cg_sense", mu=MuSpec(0.05, learnable=True))
    assert [(n, tuple(p.shape)) for n, p in layer.named_parameters()] == [("log_mu", (1,))]
    assert layer.log_mu.exp().item() == pytest.approx(0.05)  # ty: ignore[missing-union-attribute]
    assert is_physics_module(layer)
    assert not solver_layer("cg_sense", mu=MuSpec(0.05)).state_dict()


def test_the_configuration_is_refused_at_construction() -> None:
    for build, match in (
        (lambda: solver_layer("cg_sens"), "unknown solver"),
        (lambda: solver_layer("cg_sense", params={"iters": 3}), "unknown parameter"),
        (lambda: solver_layer("cg_sense", params={"mu": 1.0}, mu=MuSpec(0.1)), "given twice"),
        (lambda: solver_layer("cg_sense_b0"), "must be set"),
        (lambda: MuSpec(0.0), "> 0"),
        (lambda: MuSpec(float("nan")), "> 0"),
    ):
        with pytest.raises(ConfigurationError, match=match):
            build()


@pytest.mark.parametrize(
    "method",
    ["kt_blast", "kt_pca", "irls", "kt_focuss", "gmres_sense_b0", "bicgstab_sense_b0"],
)
def test_a_learned_mu_needs_an_exact_gradient(method: str) -> None:
    """Refused at construction, before any input could say whether it requires a gradient."""
    table = solvers.solver_meta(method)["parameters"]
    params = {k: 8 for k, v in table.items() if v.get("required") and k != "mu"}
    with pytest.raises(ConfigurationError, match=r"mu cannot be learned|has no weight mu"):
        solver_layer(method, params=params, mu=MuSpec(0.1, learnable=True))
    if "mu" in table:
        assert not list(solver_layer(method, params=params, mu=MuSpec(0.1)).parameters())


def test_a_gradient_the_solver_does_not_have_is_refused() -> None:
    params, call = split(problem("cg_sense", "cpu"))
    layer = solver_layer("cg_sense", params=params, mu=MuSpec(0.1))
    for what in ("maps", "mask"):
        with pytest.raises(RuntimeError, match=f"no gradient for {what}"):
            layer(**{**call, what: call[what].clone().requires_grad_()})
    weights = {"weights": torch.ones(B, H, W, requires_grad=True)}
    with pytest.raises(RuntimeError, match="no gradient for weights"):
        layer(**call, arrays=weights)
    with torch.no_grad():
        layer(**call, arrays=weights)

    params, call = split(problem("cg_sense_nufft", "cpu"))
    call["kspace"].requires_grad_()
    with pytest.raises(RuntimeError, match="gradient for kspace only"):
        solver_layer("cg_sense_nufft", params=params, mu=MuSpec(0.1))(**call)

    params, call = split(problem("cg_sense", "cpu"))
    call["kspace"].requires_grad_()
    with pytest.raises(RuntimeError, match="gradient for kspace only"):
        layer(**{**call, "maps": torch.stack([call["maps"]] * 2, 1), "image": None})


def test_real_channels_and_double_precision_are_refused() -> None:
    params, call = split(problem("cg_sense", "cpu"))
    layer = solver_layer("cg_sense", params=params, mu=MuSpec(0.1))
    for image in (torch.zeros(B, 2, H, W), call["image"].to(torch.complex128)):
        with pytest.raises(TypeError):
            layer(**{**call, "image": image})
    with pytest.raises(ValueError, match="mu = 0"):
        solver_layer("cg_sense", params={"mu": 0.0})(**call)


def test_a_solve_too_short_for_its_gradient(caplog: pytest.LogCaptureFixture) -> None:
    _, call = split(problem("cg_sense", "cpu"))
    image = call.pop("image").requires_grad_()
    with pytest.raises(RuntimeError, match="Raise max_iter or mu"):
        solver_layer("cg_sense", params={"max_iter": 5}, mu=MuSpec(0.01))(image=image, **call)
    layer = solver_layer("cg_sense", params={"max_iter": 5}, mu=MuSpec(0.05))
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            layer(image=image, **call)
    assert sum("Raise max_iter or mu" in r.getMessage() for r in caplog.records) == 1
    # No gradient, no claim about one.
    with torch.no_grad():
        solver_layer("cg_sense", params={"max_iter": 5}, mu=MuSpec(0.01))(image=image, **call)


def test_an_empty_item_gives_zero_and_no_gradient() -> None:
    params, call = split(problem("cg_sense", "cpu"))
    call["maps"] = call["maps"].clone()
    call["maps"][0] = 0
    image = call.pop("image").requires_grad_()
    out = solver_layer("cg_sense", params=params, mu=MuSpec(0.1))(image=image, **call)
    out.abs().sum().backward()
    assert (out[0] == 0).all()
    assert (image.grad[0] == 0).all()
    assert image.grad[1].abs().max() > 0
