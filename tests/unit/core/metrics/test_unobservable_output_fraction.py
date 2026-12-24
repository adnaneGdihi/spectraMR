"""S4: eta_null / Wiener-fraction characterization and the null-space monitor metric."""

import inspect
import subprocess
import sys

import pytest
import torch

from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.nr_consistency import InventedNullEnergy
from spectramr.core.metrics.unobservable_error import (
    unobservable_fractions,
    unobservable_output_fraction,
)
from spectramr.core.metrics.unobservable_quadratic import unobservable_quadratic
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

H = W = 16


def _problem(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(1, 1, H, W, 2, generator=g)
    e = torch.randn(1, 1, H, W, 2, generator=g)
    mask = torch.zeros(H, W)
    mask[:, ::3] = 1.0
    maps = torch.ones(1, 1, H, W, dtype=torch.complex64)
    cov = torch.eye(1, dtype=torch.complex64)
    return torch.view_as_complex(t), torch.view_as_complex(e), mask, maps, cov


def _eta(image: torch.Tensor, mask: torch.Tensor) -> float:
    return InventedNullEnergy()(image, None, context=MetricContext(mask=mask))


def test_eta_null_is_the_unsampled_share_of_k_space_energy():
    _, e, mask, _, _ = _problem()
    k = fft2c(e)
    expect = ((1 - mask) * k).abs().pow(2).sum().sqrt() / k.abs().pow(2).sum().sqrt()
    assert _eta(e, mask) == pytest.approx(float(expect), rel=1e-5)


def test_single_coil_wiener_fraction_is_eta_squared_plus_the_sampled_share_at_lambda():
    t, e, mask, maps, cov = _problem()
    f_lambda, _, _, valid = unobservable_fractions(t + e, t, maps, mask, cov)
    lam = 1.0 / float(t.abs().pow(2).mean())
    eta2 = _eta(e, mask) ** 2
    assert float(valid) == 1.0
    assert float(f_lambda) == pytest.approx(eta2 + lam / (1 + lam) * (1 - eta2), rel=1e-3)


def test_the_metric_is_registered_and_reachable_from_a_cold_import_of_the_package():
    code = (
        "import spectramr.core.metrics as m;"
        "from spectramr.core.metrics.registry import MetricsRegistry as R;"
        "print('unobservable_output_fraction' in R.list_available(),"
        " R.needs('unobservable_output_fraction'))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().startswith("True")
    assert "noise_cov" in out.stdout and "y_kspace" in out.stdout


def test_signatures_are_the_declared_ones():
    names = lambda f: list(inspect.signature(f).parameters)  # noqa: E731
    assert names(unobservable_output_fraction)[:5] == [
        "x_hat",
        "y_kspace",
        "mask",
        "coil_maps",
        "noise_cov",
    ]
    assert names(unobservable_quadratic) == ["u", "white", "observed", "lam", "iterations"]


def _nu(x_hat, y, mask, maps, cov):
    return unobservable_output_fraction(x_hat, y, mask, maps, cov)


def _tiny_noise():
    return torch.eye(1, dtype=torch.complex64) * 1e-8


def test_single_coil_nu_reduces_to_eta_null_squared():
    t, e, mask, maps, _ = _problem()
    y = fft2c(t) * mask
    nu = _nu(e, y, mask, maps, _tiny_noise())
    assert float(nu[0]) == pytest.approx(_eta(e, mask) ** 2, abs=1e-4)


def test_scaling_x_hat_by_a_constant_leaves_nu_unchanged():
    t, e, mask, maps, cov = _problem()
    y = fft2c(t) * mask
    assert torch.allclose(_nu(e, y, mask, maps, cov), _nu(2.5 * e, y, mask, maps, cov), rtol=1e-4)


def test_an_image_with_energy_only_in_null_space_reads_close_to_one():
    t, e, mask, maps, _ = _problem()
    x_null = ifft2c((1 - mask) * fft2c(e))
    assert float(_nu(x_null, fft2c(t) * mask, mask, maps, _tiny_noise())[0]) > 0.95


def test_an_image_in_range_of_the_adjoint_reads_close_to_zero():
    t, e, mask, maps, _ = _problem()
    x_range = ifft2c(mask * fft2c(e))
    assert float(_nu(x_range, fft2c(t) * mask, mask, maps, _tiny_noise())[0]) < 0.05


def test_clinical_trust_analyzer_method_name_states_it_is_a_dc_residual():
    from spectramr.infrastructure.physics.clinical_trust_analyzer import ClinicalTrustAnalyzer

    assert not hasattr(ClinicalTrustAnalyzer, "compute_null_space_residual")
    assert hasattr(ClinicalTrustAnalyzer, "compute_data_consistency_residual")
