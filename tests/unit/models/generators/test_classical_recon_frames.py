"""The k-space series route: axis order against the solver called directly, and the basis."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.generators import classical_recon as cr
from spectramr.models.generators.classical_recon_frames import TemporalBasis

pytestmark = pytest.mark.skipif(
    not cr.HAVE_SOLVERS, reason="series NOT TESTED: spectramr_io.solvers is missing"
)

_B, _C, _E, _T, _H, _W = 2, 3, 2, 5, 16, 24


def _series() -> tuple[torch.Tensor, ...]:
    """Items, encodings and frames all differ, so a swapped axis changes the result."""
    g = torch.Generator().manual_seed(3)
    maps = torch.randn(_B, _C, _H, _W, generator=g, dtype=torch.complex64) + 0.5
    maps = maps / maps.abs().square().sum(1, keepdim=True).sqrt()
    images = torch.randn(_B, _E, 1, _H, _W, generator=g, dtype=torch.complex64)
    pulse = torch.randn(_B, _E, _T, 1, 1, generator=g)
    images = images * (1 + 0.3 * pulse)
    mask = (torch.rand(_B, _E, _T, _H, _W, generator=g) < 0.7).float()
    kspace = fft2c(maps[:, :, None, None] * images[:, None]) * mask[:, None]
    return kspace, mask, maps, images


@pytest.mark.parametrize(
    ("method", "params"),
    [("cg_sense", {"max_iter": 5}), ("temporal_fft", {"lam": 0.01}), ("nuclear", {"lam": 0.1})],
)
def test_each_encoding_equals_the_solver_called_on_it_alone(method: str, params: dict) -> None:
    kspace, mask, maps, _ = _series()
    out = cr.ClassicalRecon(method=method, solver_params=params)(kspace, mask, maps)
    assert out.shape == (_B, _E, _T, _H, _W) and out.is_complex()
    for item in range(_B):
        for encoding in range(_E):
            alone = cr.solvers.solve(
                method,
                kspace[item, :, encoding].movedim(0, 1)[None],
                mask=mask[item, encoding][None],
                maps=maps[item][None, None],
                **params,
            ).image[0]
            torch.testing.assert_close(out[item, encoding], alone, rtol=1e-3, atol=1e-4)


@pytest.mark.skipif(
    cr.HAVE_SOLVERS and "complex_difference" not in cr.solvers.list_solvers(),
    reason="complex_difference NOT TESTED: the installed spectramr_io has no such solver",
)
def test_the_encodings_of_each_frame_are_solved_together() -> None:
    kspace, mask, maps, _ = _series()
    params = {"lam": 0.003, "max_iter": 20}
    model = cr.ClassicalRecon(method="complex_difference", solver_params=params)
    out = model(kspace, mask, maps)
    assert out.shape == (_B, _E, _T, _H, _W)
    for item in range(_B):
        for frame in range(_T):
            alone = cr.solvers.solve(
                "complex_difference",
                kspace[item, :, :, frame].movedim(0, 1)[None],
                mask=mask[item, :, frame][None],
                maps=maps[item][None, None],
                **params,
            ).image[0]
            torch.testing.assert_close(out[item, :, frame], alone, rtol=1e-3, atol=1e-4)


def test_a_method_of_several_outputs_gives_its_image() -> None:
    kspace, mask, maps, images = _series()
    params = {"lam_low_rank": 1e-4, "lam_sparse": 1e-4}
    out = cr.ClassicalRecon(method="l_plus_s", solver_params=params)(kspace, mask, maps)
    assert out.shape == images.shape


def test_the_basis_reaches_the_solver_and_recovers_a_series_it_spans() -> None:
    basis = TemporalBasis(kind="fourier", components=3).columns(_T, torch.device("cpu"))
    torch.testing.assert_close(basis.mH @ basis, torch.eye(3, dtype=basis.dtype))
    _, mask, maps, images = _series()
    truth = torch.einsum("betyx,tk,sk->besyx", images, basis.conj(), basis)
    kspace = fft2c(maps[:, :, None, None] * truth[:, None]) * mask[:, None]
    model = cr.ClassicalRecon(
        method="subspace_cg",
        solver_params={"mu": 0.0, "max_iter": 60},
        temporal_basis={"kind": "fourier", "components": 3},
    )
    assert model.array_names == ()
    assert model.solver_record["temporal_basis"] == {"kind": "fourier", "components": 3}
    error = (model(kspace, mask, maps) - truth).norm() / truth.norm()
    assert error < 0.02


@pytest.mark.parametrize(
    ("method", "spec", "says"),
    [
        ("subspace_cg", None, "needs model_kwargs.temporal_basis"),
        ("cg_sense", {"kind": "fourier", "components": 3}, "reads no temporal basis"),
        ("subspace_cg", {"kind": "dct", "components": 3}, "kind must be one of"),
        ("subspace_cg", {"kind": "fourier", "components": 4}, "must be odd"),
        ("subspace_cg", {"kind": "fourier", "components": 0}, "int >= 1"),
    ],
)
def test_planted_a_bad_basis_is_refused_by_the_model_and_the_audit(method, spec, says) -> None:
    with pytest.raises(ValueError, match=says):
        cr.ClassicalRecon(method=method, temporal_basis=spec)
    kwargs = {"method": method, "temporal_basis": spec}
    [refusal] = cr.ClassicalRecon.model_kwarg_refusals(kwargs, out_channels=2)
    assert says in refusal.message


def test_planted_more_components_than_frames_raises() -> None:
    basis = TemporalBasis(kind="fourier", components=5)
    basis.refuse_frames(5)
    for refused in (basis.refuse_frames, lambda n: basis.columns(n, torch.device("cpu"))):
        with pytest.raises(ValueError, match="3 frames"):
            refused(3)


def test_planted_a_coil_resolved_method_on_a_series_raises() -> None:
    kspace, mask, maps, _ = _series()
    model = cr.ClassicalRecon(6, 6, method="grappa")
    with pytest.raises(ValueError, match="scores images only"):
        model(kspace, mask, maps)


_JOINT = {"method": "llr", "solver_params": {"lam": 0.01, "shift": "fixed", "max_iter": 5}}


def test_images_folded_into_the_batch_are_solved_as_the_series_they_are() -> None:
    images, coils, n = 3, 2, 16
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(2, images, coils, n, n, dtype=torch.complex64, generator=gen)
    mask = torch.zeros(2, images, n, n)
    for i in range(images):
        mask[:, i, :, i % 2 :: 2] = 1.0
    x = x * mask[:, :, None]
    maps = torch.full((2, coils, n, n), 2**-0.5, dtype=torch.complex64)
    folded = torch.view_as_real(x.flatten(0, 1)).permute(0, 1, 4, 2, 3).flatten(1, 2)
    rows = {
        "mask": mask.flatten(0, 1)[:, None],
        "sensitivity_maps": maps.repeat_interleave(images, 0),
    }
    out = cr.ClassicalRecon(2 * coils, 2, joint_images=images, **_JOINT)(folded, **rows)
    want = cr.solvers.solve(
        "llr", x, mask=mask, maps=maps[:, None], **_JOINT["solver_params"]
    ).image
    assert out.shape == (2 * images, 2, n, n)
    got = torch.complex(out[:, 0], out[:, 1]).unflatten(0, (2, images))
    assert torch.equal(got, want.reshape(got.shape))


@pytest.mark.parametrize(
    ("kwargs", "says"),
    [
        ({**_JOINT, "joint_images": 1}, "int >= 2"),
        ({**_JOINT, "joint_images": True}, "int >= 2"),
        ({"method": "cg_sense", "joint_images": 3}, "'cg_sense' does not"),
    ],
)
def test_planted_a_joint_series_the_method_cannot_solve_is_refused(kwargs, says) -> None:
    with pytest.raises(ValueError, match=says):
        cr.ClassicalRecon(4, 2, **kwargs)
    assert says in str(cr.ClassicalRecon.model_kwarg_refusals(kwargs, out_channels=2)[0])


def test_planted_rows_of_no_whole_series_are_refused() -> None:
    model = cr.ClassicalRecon(4, 2, joint_images=3, **_JOINT)
    with pytest.raises(ValueError, match="joint_images: 3 does not divide"):
        model(torch.zeros(4, 4, 8, 8), mask=torch.ones(4, 1, 8, 8))
