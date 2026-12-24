"""D5: the coloured-noise owner, the prewhitener and the whiteness report; the twin-knob plant stays xfail."""

import dataclasses
import types

import pytest
import torch

from spectramr.infrastructure.physics.coil_basis import whiten_coils, zca_whitener
from spectramr.infrastructure.physics.coil_noise_model import injection_coil_factor
from spectramr.infrastructure.physics.digital_twin.receiver_noise import _add_receiver_noise
from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler
from spectramr.infrastructure.physics.noise_whiteness import (
    WhitenessReport,
    noise_whiteness_report,
)
from spectramr.infrastructure.training.strategies.robust_ssdu import inject_noisier_kspace

N_SIDE = 320  # 102400 k-space locations, so N >= 1e5 draws per coil vector
SIGMA = single_repetition_covariance(dtype=torch.complex128)
SHAPE = (1, 4, N_SIDE, N_SIDE)


def _cov(z: torch.Tensor) -> torch.Tensor:
    v = z.movedim(-3, 0).reshape(z.shape[-3], -1).to(torch.complex128)
    return v @ v.conj().T / v.shape[1]


def _deviation(c: torch.Tensor, ref: torch.Tensor) -> float:
    return float(torch.linalg.norm(c - ref) / torch.linalg.norm(ref))


def _sampler_draw(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    support = torch.ones(N_SIDE, N_SIDE, dtype=torch.bool)
    return M4RawNoiseSampler().sample(SHAPE, support, generator=g)


def _factor_draw(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    zeros = torch.zeros(SHAPE, dtype=torch.complex64)
    return inject_noisier_kspace(
        zeros,
        torch.ones(1, 1, N_SIDE, N_SIDE),
        1.0,
        generator=g,
        coil_factor=injection_coil_factor("committed_m4raw"),
    )


def test_injection_coil_factor_and_sampler_cholesky_draw_share_one_target_covariance():
    shape_cov = SIGMA * (4 / SIGMA.diagonal().real.sum())  # the factor keeps the shape, trace C
    from_factor, from_sampler = _cov(_factor_draw(1)), _cov(_sampler_draw(2))
    assert _deviation(from_factor, shape_cov) < 0.03
    assert _deviation(from_sampler, SIGMA) < 0.03
    # Same shape: the sampler's draw rescaled to trace C is the factor's covariance.
    assert _deviation(from_sampler * (4 / from_sampler.diagonal().real.sum()), shape_cov) < 0.03


def test_zca_whitener_whitens_the_sampler_draw_to_identity_within_five_percent():
    whiten, _ = zca_whitener(SIGMA.to(torch.complex64))
    white = whiten_coils(_sampler_draw(3), whiten)
    eye = torch.eye(4, dtype=torch.complex128)
    assert float(torch.linalg.norm(_cov(white) - eye) / 2.0) < 0.05


def test_the_twin_receiver_noise_is_white_across_coils_today():
    twin = types.SimpleNamespace(_get_effective_cf=lambda name, cf: cf, snr_range=(10.0, 10.0), _coloured_noise=None)
    k = torch.randn(SHAPE, dtype=torch.complex64)
    noise = _add_receiver_noise(twin, k, 20.0, 1.0, (1, 2, 3)) - k
    c = _cov(noise)
    assert _deviation(c / c.diagonal().real.mean(), torch.eye(4, dtype=torch.complex128)) < 0.05


def test_whiteness_declarations_are_frozen():
    report = WhitenessReport(0.01, 0.0, 10)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.n_samples = 1  # type: ignore[misc]


def test_noise_whiteness_is_reachable_from_a_cold_import_of_the_package():
    import subprocess
    import sys

    code = (
        "import spectramr.infrastructure.physics.noise_whiteness as m, "
        "spectramr.infrastructure.physics.coil_noise_model as c;"
        "print(callable(m.noise_whiteness_report), callable(c.injection_coil_factor))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True True"


def test_whitening_with_the_right_sigma_passes_the_whiteness_check():
    whiten, _ = zca_whitener(SIGMA.to(torch.complex64))
    report = noise_whiteness_report(whiten_coils(_sampler_draw(4), whiten))
    assert report.coil_covariance_deviation <= 0.05
    assert abs(report.lag1_autocorrelation) <= 0.05


def test_whitening_with_the_wrong_sigma_fails_the_whiteness_check():
    wrong = torch.diag(torch.tensor([4.0, 1.0, 1.0, 0.25], dtype=torch.complex64)) * 28.0
    whiten, _ = zca_whitener(wrong)
    report = noise_whiteness_report(whiten_coils(_sampler_draw(5), whiten))
    assert report.coil_covariance_deviation > 0.05


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="SPEC-LIFECYCLE-001 D5")
def test_twin_noise_with_committed_m4raw_covariance_matches_the_target():
    # Plant only: noise_covariance: committed_m4raw is not a twin knob yet, the twin draws AWGN.
    twin = types.SimpleNamespace(_get_effective_cf=lambda name, cf: cf, snr_range=(10.0, 10.0), _coloured_noise=None)
    k = torch.randn(SHAPE, dtype=torch.complex64)
    c = _cov(_add_receiver_noise(twin, k, 20.0, 1.0, (1, 2, 3)) - k)
    shape_cov = SIGMA * (4 / SIGMA.diagonal().real.sum())
    assert _deviation(c * (4 / c.diagonal().real.sum()), shape_cov) < 0.05


def test_location_wise_split_leaves_coloured_noise_unbiased_without_whitening():
    # S1 / Prop. 2: the hold-out cross term E Re<f(n_Lambda), n_Theta> vanishes when the noise is
    # coil-coloured but independent across k-locations; a per-coil split of one location does not.
    g = torch.Generator().manual_seed(0)
    n, locs, coils = 40000, 6, 4
    factor = torch.linalg.cholesky(SIGMA).to(torch.complex64)
    w = torch.complex(*(torch.randn(n, locs, coils, generator=g) for _ in range(2))) / 2**0.5
    noise = w @ factor.T  # [n, locs, C], coloured across coils, independent across locations
    q = torch.complex(*(torch.randn(3 * coils, 3 * coils, generator=g) for _ in range(2)))
    lam_noise, theta_noise = noise[:, :3].reshape(n, -1), noise[:, 3:].reshape(n, -1)
    cross = ((lam_noise @ q.T).conj() * theta_noise).real.sum(1)
    sem = cross.std() / n**0.5
    assert abs(float(cross.mean())) < 4 * float(sem)
    # Control: predicting coil 0 from coil 1 at the SAME location couples the correlated noise.
    same_loc = (noise[:, :, 1].conj() * noise[:, :, 0]).real.sum(1)
    assert abs(float(same_loc.mean())) > 8 * float(same_loc.std() / n**0.5)
