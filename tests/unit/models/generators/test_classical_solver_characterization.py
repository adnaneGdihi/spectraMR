"""The torch FISTA baselines against the ``spectramr_io`` solvers at the same knobs.

The bound is what a later switch of ``classical_sense`` / ``cs_l1_wavelet_sense`` relies on.
"""

from __future__ import annotations

import inspect

import pytest
import torch

pytest.importorskip(
    "spectramr_io.solvers",
    reason="solver characterization NOT TESTED: the installed spectramr_io has no `solvers`",
)

from spectramr.infrastructure.physics.multicoil_ei_operator import (
    MulticoilEIOperator,
    interleaved_to_complex,
)
from spectramr.models.generators.classical_sense_backbone import ClassicalSenseBackbone
from spectramr.models.generators.cs_l1_wavelet_sense import CSL1WaveletSENSE

#: Relative L2 difference; 2e-6 to 8e-6 measured on M4Raw slices at 100 iterations.
BOUND = 1e-4
LAM, ITERATIONS = 0.02, 30


def _problem() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(y, mask, maps, b=A^H y)`` for a random 4-coil R2-like line mask."""
    gen = torch.Generator().manual_seed(0)
    image = torch.randn(1, 1, 64, 64, dtype=torch.complex64, generator=gen)
    maps = torch.randn(1, 4, 64, 64, dtype=torch.complex64, generator=gen)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    mask = (torch.rand(1, 1, 1, 64, generator=gen) < 0.5).float().expand(1, 1, 64, 64).clone()
    mask[..., 28:36] = 1.0
    operator = MulticoilEIOperator(maps, mask, where="test")
    y = operator.forward(image)
    return y, mask, maps, operator.adjoint(y)


def _solve(method: str, y, mask, maps, b, **params) -> torch.Tensor:
    lipschitz = float(MulticoilEIOperator(maps, mask, where="test").lipschitz_bound())
    given = {
        "lam": LAM,
        "lambda_scale": "absolute",
        "max_iter": ITERATIONS,
        "tol": 0.0,
        "lipschitz": lipschitz,
        **params,
    }
    from spectramr_io import solvers

    return solvers.solve(method, y, mask=mask, maps=maps, x_init=b[:, 0], **given).image


def _close(new: torch.Tensor, old: torch.Tensor) -> None:
    assert float((new - old).norm() / old.norm()) < BOUND


def test_cs_l1_wavelet_sense_matches_l1_wavelet() -> None:
    y, mask, maps, b = _problem()
    model = CSL1WaveletSENSE(lambda_reg=LAM, num_iterations=ITERATIONS, wavelet="db4", levels=4)
    old = model(torch.cat([b.real, b.imag], 1), mask=mask, sensitivity_maps=maps)
    _close(_solve("l1_wavelet", y, mask, maps, b, levels=4), torch.complex(old[:, 0], old[:, 1]))


def test_cs_l1_wavelet_sense_matches_the_solver_fed_the_same_adjoint() -> None:
    """The arm holds ``A^H y`` only; ``adjoint=`` takes it in place of k-space."""
    from spectramr_io import solvers

    if "adjoint" not in inspect.signature(solvers.solve).parameters:
        pytest.skip("adjoint= NOT TESTED: the installed spectramr_io solvers take k-space only")
    _, mask, maps, b = _problem()
    model = CSL1WaveletSENSE(lambda_reg=LAM, num_iterations=ITERATIONS, wavelet="db4", levels=4)
    old = model(torch.cat([b.real, b.imag], 1), mask=mask, sensitivity_maps=maps)
    new = solvers.solve(
        "l1_wavelet",
        adjoint=b[:, 0],
        mask=mask,
        maps=maps,
        x_init=b[:, 0],
        lam=LAM,
        lambda_scale="absolute",
        levels=4,
        max_iter=ITERATIONS,
        tol=0.0,
        lipschitz=float(MulticoilEIOperator(maps, mask, where="test").lipschitz_bound()),
    ).image
    _close(new, torch.complex(old[:, 0], old[:, 1]))


@pytest.mark.parametrize(
    ("regularization", "method", "knobs", "params"),
    [
        (
            "wavelet",
            "l1_wavelet",
            {"classical_wavelet": "db4", "classical_levels": 4},
            {"levels": 4},
        ),
        ("identity", "l1_image", {}, {}),
    ],
)
def test_classical_sense_matches_the_solver(regularization, method, knobs, params) -> None:
    y, mask, maps, b = _problem()
    backbone = ClassicalSenseBackbone(
        8,
        kspace_log_scaled=False,
        knobs={
            "classical_regularization": regularization,
            "classical_lambda": LAM,
            "classical_num_iterations": ITERATIONS,
            "classical_step_size": None,
            **knobs,
        },
    )
    field = torch.view_as_real(y).movedim(-1, 2).flatten(1, 2)
    old = interleaved_to_complex(backbone(field, mask=mask, smaps=maps))
    full = MulticoilEIOperator(maps, torch.ones_like(mask), where="test")
    image = _solve(method, y, mask, maps, b, **params)
    _close(full.forward(image[:, None]), old)
