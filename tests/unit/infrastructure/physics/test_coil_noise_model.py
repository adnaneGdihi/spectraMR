"""D5: the one coloured-noise owner (factor, prewhitener) and its refusals."""

import pytest
import torch

from spectramr.infrastructure.physics.coil_noise_model import (
    CoilNoiseModel,
    coil_noise_factor,
    committed_noise_model,
    injection_coil_factor,
)
from spectramr.infrastructure.physics.noise_whiteness import noise_whiteness_report


def _psi() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    a = torch.complex(*(torch.randn(4, 4, generator=g, dtype=torch.float64) for _ in range(2)))
    return a @ a.conj().T + 0.5 * torch.eye(4, dtype=torch.float64)


def test_factor_reproduces_the_covariance_and_trace_normalisation_keeps_the_shape():
    psi = _psi()
    plain = coil_noise_factor(psi)
    assert torch.allclose(plain @ plain.conj().T, psi)
    shaped = coil_noise_factor(psi, trace_normalised=True)
    assert float((shaped @ shaped.conj().T).diagonal().real.sum()) == pytest.approx(4.0)


def test_prewhitened_correlated_noise_is_within_five_percent_of_identity():
    psi = _psi()
    model = CoilNoiseModel.from_covariance(psi)
    g = torch.Generator().manual_seed(1)
    w = torch.complex(
        *(torch.randn(1, 4, 256, 256, generator=g, dtype=torch.float64) for _ in range(2))
    )
    noise = torch.einsum("ij,bj...->bi...", coil_noise_factor(psi), w / 2**0.5).to(torch.complex64)
    assert noise_whiteness_report(noise).coil_covariance_deviation > 0.5
    report = noise_whiteness_report(model.whiten(noise))
    assert report.coil_covariance_deviation < 0.05
    assert abs(report.lag1_autocorrelation) < 0.05
    assert model.whitened_covariance_deviation() < 1e-5


def test_committed_model_whitens_its_own_covariance():
    assert committed_noise_model().whitened_covariance_deviation() < 1e-5


def test_a_non_psd_covariance_raises_in_both_routes():
    bad = torch.diag(torch.tensor([1.0, -1.0, 1.0, 1.0], dtype=torch.complex64))
    with pytest.raises(ValueError, match="not positive definite"):
        coil_noise_factor(bad)
    with pytest.raises(ValueError, match="positive definite"):
        CoilNoiseModel.from_covariance(bad)


def test_injection_source_is_validated():
    assert injection_coil_factor("white") is None
    assert injection_coil_factor("committed_m4raw").shape == (4, 4)
    with pytest.raises(ValueError, match="unknown noise_covariance"):
        injection_coil_factor("measured")
