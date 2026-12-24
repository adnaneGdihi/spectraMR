"""pc_sampler_consistency: registered, integrates the VE-SDE, and re-imposes the measurement."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator
from spectramr.models.diffusion.samplers import get_sampler, list_available
from spectramr.models.diffusion.samplers.pc_consistency import GridRealConsistency
from spectramr.models.diffusion.samplers.pc_sampler_consistency import (
    SAMPLING_EPS,
    PCSamplerConsistency,
)
from spectramr.models.diffusion.score_sde.sde import VESDE

pytestmark = pytest.mark.unit

_GRID = {"consistency": "grid_real"}


def _point_mass_score(x0: torch.Tensor, sde: VESDE, floor: float = 1e-2):
    """Exact score of N(x0, (sigma(t)^2 + floor^2) I): the data distribution is a point mass."""

    def score(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        var = sde.sigma(t).view(-1, 1, 1, 1) ** 2 + floor**2
        return (x0 - x) / var

    return score


def test_registered_under_the_dc_method_name() -> None:
    assert "pc_sampler_consistency" in list_available()


def test_unconditional_chain_recovers_the_point_mass() -> None:
    torch.manual_seed(0)
    sde = VESDE(sigma_min=0.01, sigma_max=5.0, N=200)
    x0 = torch.rand(1, 1, 8, 8)
    sampler = get_sampler(
        "pc_sampler_consistency",
        score_fn=_point_mass_score(x0, sde),
        sde=sde,
        n_steps=200,
        **_GRID,
    )
    zero_mask = torch.zeros(1, 1, 8, 8)
    out = sampler.sample(torch.zeros(1, 1, 8, 8, dtype=torch.complex64), zero_mask)
    assert out.shape == x0.shape and not torch.is_complex(out)
    assert torch.allclose(out, x0, atol=0.05)


def test_full_mask_returns_the_measured_image() -> None:
    sde = VESDE(sigma_min=0.01, sigma_max=5.0, N=10)
    x_true = torch.rand(2, 1, 8, 8)
    wrong_prior = _point_mass_score(torch.zeros_like(x_true), sde)
    sampler = PCSamplerConsistency(wrong_prior, sde, n_steps=10, **_GRID)
    mask = torch.ones(1, 1, 8, 8)
    out = sampler.sample(fft2c(x_true) * mask, mask)
    assert torch.allclose(out, x_true, atol=1e-5)


def test_consistency_pins_the_measured_bins_on_a_conjugate_symmetric_mask() -> None:
    """On a support closed under k -> -k the real projection is lossless, so y is held exactly."""
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., 3:6, :] = 1.0  # rows 3, 4, 5 around the centre row 4
    y = fft2c(torch.rand(1, 1, 8, 8)) * mask
    x = torch.randn(1, 1, 8, 8)
    out = GridRealConsistency(y, mask, 1.0)(x)
    assert not torch.is_complex(out)
    assert torch.allclose(fft2c(out) * mask, y, atol=1e-5)
    assert torch.allclose(fft2c(out) * (1 - mask), fft2c(x) * (1 - mask), atol=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"n_steps": 0}, ValueError),
        ({"snr": 0.0}, ValueError),
        ({"dc_weight": 0.0}, ValueError),
        ({"consistency": "soft"}, ValueError),
    ],
)
def test_invalid_knobs_raise(kwargs: dict, error: type) -> None:
    sde = VESDE(sigma_min=0.01, sigma_max=5.0, N=4)
    base = {"score_fn": lambda x, t: x, "sde": sde, "n_steps": 4, **_GRID}
    with pytest.raises(error):
        PCSamplerConsistency(**{**base, **kwargs})


def test_the_consistency_step_is_required() -> None:
    with pytest.raises(TypeError, match="consistency"):
        PCSamplerConsistency(lambda x, t: x, VESDE(0.01, 5.0, N=2), n_steps=2)


def test_non_sde_and_missing_measurement_raise() -> None:
    with pytest.raises(TypeError):
        PCSamplerConsistency(lambda x, t: x, object(), n_steps=2, **_GRID)
    sampler = PCSamplerConsistency(lambda x, t: x, VESDE(0.01, 5.0, N=2), n_steps=2, **_GRID)
    with pytest.raises(ValueError):
        sampler.sample(None, torch.ones(1, 1, 4, 4))
    with pytest.raises(TypeError):
        sampler.sample(torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4))


# ---------------------------------------------------------------------------
# grid_real is numerically the pre-change sampler (experiment_72's path).
# ---------------------------------------------------------------------------


def _pre_change_sample(sampler, measurement, mask):
    """The sampler body before the consistency seam, verbatim except for attribute access."""

    def consistency(x):
        k = fft2c(x)
        k = k + (sampler.dc_weight * mask) * (measurement - k)
        return ifft2c(k).real.to(x.dtype)

    def langevin(x, t_vec):
        score = sampler.score_fn(x, t_vec)
        noise = torch.randn_like(x)
        batch = x.shape[0]
        grad_norm = torch.linalg.vector_norm(score.reshape(batch, -1), dim=-1).mean()
        noise_norm = torch.linalg.vector_norm(noise.reshape(batch, -1), dim=-1).mean()
        step = 2.0 * (sampler.snr * noise_norm / grad_norm.clamp_min(1e-12)) ** 2
        return x + step * score + torch.sqrt(2.0 * step) * noise

    shape = tuple(measurement.shape)
    times = torch.linspace(1.0, SAMPLING_EPS, sampler.n_steps)
    sigmas = sampler.sde.sigma(times)
    sigmas_next = torch.cat([sigmas[1:], sigmas.new_zeros(1)])
    x = sampler.sde.prior_sampling(shape, measurement.device)
    x_mean = x
    for i in range(sampler.n_steps):
        t_vec = times[i].expand(shape[0])
        for _ in range(sampler.corrector_steps):
            x = consistency(langevin(x, t_vec))
        variance = sigmas[i] ** 2 - sigmas_next[i] ** 2
        x_mean = x + variance * sampler.score_fn(x, t_vec)
        x = x_mean + torch.sqrt(variance) * torch.randn_like(x)
        x_mean = consistency(x_mean)
        x = consistency(x)
    return x_mean


@pytest.mark.parametrize(("dc_weight", "corrector_steps"), [(1.0, 1), (0.5, 2), (1.0, 0)])
def test_grid_real_is_bitwise_the_pre_change_sampler(
    dc_weight: float, corrector_steps: int
) -> None:
    sde = VESDE(0.01, 5.0, N=6)
    torch.manual_seed(1)
    x0 = torch.rand(2, 1, 8, 8)
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., ::3, :] = 1
    sampler = PCSamplerConsistency(
        _point_mass_score(x0, sde),
        sde,
        n_steps=6,
        corrector_steps=corrector_steps,
        dc_weight=dc_weight,
        **_GRID,
    )
    y = fft2c(x0) * mask
    torch.manual_seed(7)
    expected = _pre_change_sample(sampler, y, mask)
    torch.manual_seed(7)
    assert torch.equal(sampler.sample(y, mask), expected)


# ---------------------------------------------------------------------------
# sense_complex: multi-coil SENSE data consistency on a complex image.
# ---------------------------------------------------------------------------

_C, _N = 4, 16


def _sense_problem(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(x*, y = A x*, mask, maps)`` with RSS-normalised maps and a 2x line mask plus ACS."""
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(1, _C, _N, _N, dtype=torch.complex64, generator=g)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    mask = torch.zeros(1, 1, _N, _N)
    mask[..., ::2] = 1
    mask[..., 6:10] = 1
    x_star = torch.randn(1, 2, _N, _N, generator=g)
    y = MulticoilEIOperator(maps, mask, where="test").forward(x_star)
    return x_star, y, mask, maps


def _sense_sampler(x_star: torch.Tensor, sde: VESDE, n_steps: int) -> PCSamplerConsistency:
    return PCSamplerConsistency(
        lambda x, t: (x_star - x) / sde.sigma(t).view(-1, 1, 1, 1) ** 2,
        sde,
        n_steps=n_steps,
        consistency="sense_complex",
    )


def test_an_oracle_delta_prior_converges_on_a_consistent_multicoil_problem() -> None:
    x_star, y, mask, maps = _sense_problem()
    sde = VESDE(0.01, 5.0, N=50)
    out = _sense_sampler(x_star, sde, 50).sample(
        y, mask, shape=x_star.shape, maps=maps, generator=torch.Generator().manual_seed(0)
    )
    assert out.shape == x_star.shape and not torch.is_complex(out)
    assert float((out - x_star).norm() / x_star.norm()) < 1e-3


def test_the_same_generator_seed_gives_bitwise_equal_samples() -> None:
    x_star, y, mask, maps = _sense_problem()
    sampler = _sense_sampler(torch.zeros_like(x_star), VESDE(0.01, 5.0, N=5), 5)
    draws = [
        sampler.sample(
            y, mask, shape=x_star.shape, maps=maps, generator=torch.Generator().manual_seed(3)
        )
        for _ in range(2)
    ]
    assert torch.equal(*draws)
    other = sampler.sample(
        y, mask, shape=x_star.shape, maps=maps, generator=torch.Generator().manual_seed(4)
    )
    assert not torch.equal(draws[0], other)


def test_every_tensor_is_made_on_the_input_device() -> None:
    """Under a meta default device, a draw made without ``device=`` lands on meta and fails."""
    x_star, y, mask, maps = _sense_problem()
    sampler = _sense_sampler(x_star, VESDE(0.01, 5.0, N=3), 3)
    g = torch.Generator().manual_seed(0)
    with torch.device("meta"):
        out = sampler.sample(y, mask, shape=x_star.shape, maps=maps, generator=g)
    assert out.device.type == "cpu" and torch.isfinite(out).all()


def test_maps_belong_to_sense_complex_only() -> None:
    x_star, y, mask, maps = _sense_problem()
    sense = _sense_sampler(x_star, VESDE(0.01, 5.0, N=2), 2)
    with pytest.raises(ValueError, match="needs the coil maps"):
        sense.sample(y, mask, shape=x_star.shape)
    with pytest.raises(ValueError, match="needs the image shape"):
        sense.sample(y, mask, maps=maps)
    grid = PCSamplerConsistency(lambda x, t: x, VESDE(0.01, 5.0, N=2), n_steps=2, **_GRID)
    with pytest.raises(ValueError, match="reads no coil maps"):
        grid.sample(y[:, :1], mask, maps=maps)


def test_a_sense_sample_does_not_depend_on_its_batch_mate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-sample Langevin norms: scaling sample 1's measurement by 30 leaves sample 0 alone.

    One generator seeded alike draws the same noise for index 0 in both runs, so any change
    in sample 0 comes from the step size alone.
    """
    from spectramr.models.diffusion.samplers.pc_consistency import SenseComplexConsistency

    x_star, y, mask, maps = _sense_problem()
    x_star, y = x_star.repeat(2, 1, 1, 1), y.repeat(2, 1, 1, 1)
    mask, maps = mask.repeat(2, 1, 1, 1), maps.repeat(2, 1, 1, 1)
    sde = VESDE(0.01, 5.0, N=4)
    # A Gaussian prior N(0, (sigma^2 + 1) I): the sample keeps a trace of every step size.
    sampler = PCSamplerConsistency(
        lambda x, t: -x / (sde.sigma(t).view(-1, 1, 1, 1) ** 2 + 1.0),
        sde,
        n_steps=4,
        consistency="sense_complex",
    )

    def run(scale: float) -> torch.Tensor:
        scaled = y.clone()
        scaled[1] = scaled[1] * scale
        return sampler.sample(
            scaled, mask, shape=x_star.shape, maps=maps, generator=torch.Generator().manual_seed(0)
        )

    assert torch.allclose(run(1.0)[0], run(30.0)[0], rtol=1e-6, atol=1e-6)
    # Teeth: the batch-averaged step (the grid_real behaviour) couples them.
    monkeypatch.setattr(SenseComplexConsistency, "per_sample_step", False)
    assert not torch.allclose(run(1.0)[0], run(30.0)[0], rtol=1e-3, atol=1e-3)
