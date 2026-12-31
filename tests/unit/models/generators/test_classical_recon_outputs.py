"""The scored tensor of a ``classical_recon`` method, chosen by its row and not by a name."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("spectramr_io.solvers", reason="no `solvers` in spectramr_io")

from spectramr.core.metrics.sense_image_metrics import sense_scoring_pair
from spectramr.data.volume_types import channel_stacked_to_complex
from spectramr.infrastructure.physics.coil_sensitivity import coil_combine_sense, coil_support
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.generators import classical_recon as cr
from spectramr.models.generators.classical_recon_outputs import (
    delivered,
    expected_out_channels,
    one_image,
    returns_maps,
    unscored_outputs,
)

RECON, FIT = "reconstruction", "parameter_mapping"


def _meta(domain: str, task: str = RECON, outputs: tuple[str, ...] = ("a", "b")) -> dict:
    return {
        "name": "planted",
        "output_domain": domain,
        "task": task,
        "algorithm": "cg",
        "outputs": [(n, "complex64", "") for n in outputs],
    }


@pytest.mark.parametrize(
    ("domain", "task", "channels"),
    [
        ("image", RECON, 2),
        ("kspace", RECON, 8),
        ("coil_images", RECON, 8),
        ("image_and_coils", RECON, 8),
        ("image", FIT, None),
    ],
)
def test_the_row_decides_the_channel_count(domain: str, task: str, channels: int | None) -> None:
    meta = _meta(domain, task)
    assert returns_maps(meta) is (task == FIT) and unscored_outputs(meta) is None
    assert expected_out_channels(meta, 8) == channels


def test_planted_a_domain_nothing_scores() -> None:
    assert "'sinogram'" in unscored_outputs(_meta("sinogram"))


def test_the_first_output_is_scored_under_any_name() -> None:
    first, second = torch.randn(2, 1, 4, 4, dtype=torch.complex64)
    out = delivered({"b": second, "a": first}, _meta("image"), None)
    assert torch.equal(channel_stacked_to_complex(out)[:, 0], first)


def test_every_reconstruction_row_puts_its_unit_carrying_output_first() -> None:
    for method in cr.solvers.list_solvers():
        meta = cr.solver_meta(method)
        if not returns_maps(meta) and unscored_outputs(meta) is None:
            assert meta["outputs"][0][2] == "as_input", method


def _coils() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """An image, faded maps (coil power from 0.2 to 1) and the k-space they make."""
    g = torch.manual_seed(0)
    image = torch.randn(1, 32, 32, dtype=torch.complex64, generator=g)
    fade = torch.linspace(0.2, 1.0, 32).sqrt()
    maps = torch.stack((fade.expand(32, 32), 1j * fade.expand(32, 32)))[None] / 2**0.5
    return image, maps, fft2c(maps * image[:, None])


@pytest.mark.parametrize("transform", ["sense_magnitude", "sense_weighted_magnitude"])
@pytest.mark.parametrize("method", ["zero_filled", "cg_sense"])
def test_an_exact_image_scores_exact_under_faded_maps(method: str, transform: str) -> None:
    """Without the division an adjoint image carries the coil power twice (or once too often)."""
    _, maps, kspace = _coils()
    stacked = torch.view_as_real(kspace).movedim(-1, 2).flatten(1, 2)
    params = {} if method == "zero_filled" else {"mu": 0.0}
    model = cr.ClassicalRecon(4, 2, method=method, solver_params=params)
    out = model(stacked, mask=torch.ones(1, 1, 32, 32), sensitivity_maps=maps)
    pred, target = sense_scoring_pair(out, kspace, maps, metric=transform)
    torch.testing.assert_close(pred.abs(), target.abs(), atol=1e-4, rtol=0)


def test_an_adjoint_image_is_the_sense_combine_where_the_maps_measure() -> None:
    _, maps, kspace = _coils()
    maps = maps * (torch.arange(32) > 4)
    stacked = torch.view_as_real(kspace).movedim(-1, 2).flatten(1, 2)
    model = cr.ClassicalRecon(4, 2, method="zero_filled")
    out = model(stacked, mask=torch.ones(1, 1, 32, 32), sensitivity_maps=maps)
    combined = coil_combine_sense(ifft2c(kspace), maps) * coil_support(maps)
    torch.testing.assert_close(torch.complex(out[:, 0], out[:, 1]), combined[:, 0])


def _object() -> torch.Tensor:
    """A real disc with a slope, off centre, so no k-space line is zero by symmetry."""
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, 64)] * 2, indexing="ij")
    disc = (y - 0.1) ** 2 + (x + 0.07) ** 2 < 0.45
    return (disc * (1 + 0.5 * x + 0.3 * y)).to(torch.complex64)[None]


def _errors(method: str, maps: torch.Tensor, mask: torch.Tensor, params: dict) -> tuple:
    """The method's and zero filling's error under ``sense_weighted_magnitude``."""
    kspace = fft2c(maps * _object()[:, None])
    stacked = torch.view_as_real(kspace * mask).movedim(-1, 2).flatten(1, 2)
    channels = stacked.shape[1]
    model = cr.ClassicalRecon(channels, channels, method=method, solver_params=params)
    out = model(stacked, mask=mask, sensitivity_maps=maps)
    assert out.shape == stacked.shape
    # A coil-resolved method reads no maps: they serve the metric only.
    assert torch.equal(out, model(stacked, mask=mask))
    errors = []
    for candidate in (out, stacked):
        pair = sense_scoring_pair(candidate, kspace, maps, metric="sense_weighted_magnitude")
        errors.append((pair[0].abs() - pair[1].abs()).norm())
    return tuple(errors)


@pytest.mark.parametrize("method", ["homodyne", "pocs_pf"])
def test_coil_images_reach_the_metric_as_their_kspace(method: str) -> None:
    """A real object: Hermitian symmetry holds per coil, so a half scan gives it back."""
    maps = torch.tensor([0.6, 0.8]).reshape(1, 2, 1, 1).expand(1, 2, 64, 64).to(torch.complex64)
    mask = torch.zeros(1, 1, 64, 64)
    mask[..., 15:] = 1
    error, zero_filled = _errors(method, maps, mask, {"pe_axis": "w"})
    assert error < 0.5 * zero_filled


def test_nlinv_is_scored_on_its_own_maps_times_its_image() -> None:
    if "nlinv" not in cr.solvers.list_solvers():
        pytest.skip("nlinv NOT TESTED: the installed spectramr_io has no such solver")
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, 64)] * 2, indexing="ij")
    corners = ((-1, -1), (-1, 1), (1, -1), (1, 1))
    size = [torch.exp(-((y - a) ** 2 + (x - b) ** 2) / 1.5) for a, b in corners]
    maps = torch.stack(
        [torch.polar(m, a * y + b * x) for m, (a, b) in zip(size, corners, strict=True)]
    )
    maps = (maps / maps.abs().square().sum(0).sqrt())[None]
    mask = torch.zeros(1, 1, 64, 64)
    mask[..., ::2] = 1
    mask[..., 24:40] = 1
    error, zero_filled = _errors("nlinv", maps, mask, {})
    assert error < 0.5 * zero_filled


@pytest.mark.parametrize("method", ["homodyne", "pocs_pf"])
def test_planted_demodulated_coils_are_refused(method: str) -> None:
    """The metric combines the coils with the target's maps, which carry their phase."""
    kwargs = {"method": method, "solver_params": {"pe_axis": "w"}}
    assert cr.ClassicalRecon.model_kwarg_refusals(kwargs, out_channels=8) == []
    kwargs["solver_params"]["output_phase"] = "demodulated"
    [refusal] = cr.ClassicalRecon.model_kwarg_refusals(kwargs, out_channels=8)
    assert "drops the coil phases" in str(refusal)


@pytest.mark.parametrize("method", ["homodyne", "pocs_pf"])
def test_partial_fourier_returns_kspace_the_scorer_reads(method: str) -> None:
    """A real object under two coils of smooth phase: nearer to the full k-space than the block."""
    grid = torch.linspace(-1, 1, 64)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    obj = ((x**2 + y**2) < 0.5).float() + ((x - 0.2) ** 2 + y**2 < 0.05).float()
    coils = torch.stack([obj * torch.exp(1j * (0.6 * x + 0.3)), obj * torch.exp(-0.5j * y)])[None]
    full = fft2c(coils)
    mask = (torch.arange(64) >= 16).float().expand(1, 1, 64, 64)
    model = cr.ClassicalRecon(4, 4, method=method, solver_params={"pe_axis": "w"})
    from spectramr.data.volume_types import complex_to_channel_stacked

    got = channel_stacked_to_complex(model(complex_to_channel_stacked(full * mask), mask))
    assert got.shape == full.shape
    assert (got - full).norm() < 0.5 * (full * mask - full).norm()


@pytest.mark.parametrize("domain", ["image", "kspace", "coil_images", "image_and_coils"])
def test_every_domain_gives_the_same_one_image(domain) -> None:
    g = torch.Generator().manual_seed(0)
    image = torch.randn(2, 8, 6, dtype=torch.complex64, generator=g)
    maps = torch.randn(2, 4, 8, 6, dtype=torch.complex64, generator=g)
    coils = image[:, None] * maps
    first = {"kspace": fft2c(coils), "coil_images": coils}.get(domain, image)
    out = one_image(_meta(domain), {"a": first, "b": maps}, maps)
    support = coil_support(maps)[:, 0]
    assert out.shape == image.shape
    torch.testing.assert_close(out, image * support, atol=1e-5, rtol=1e-5)
