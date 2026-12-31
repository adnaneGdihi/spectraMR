"""Strategy terms that call the registered definition: unchanged totals, and the switched values."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.diffeomorphic_recon_strategy import (
    DiffeomorphicReconStrategy,
)
from spectramr.infrastructure.training.strategies.equivariant_imaging_band import scored_anchor
from spectramr.infrastructure.training.strategies.generative import GenerativeTrainingStrategy
from spectramr.infrastructure.training.strategies.kspace_inr_strategy import KSpaceINRStrategy
from spectramr.infrastructure.training.strategies.multi_acquisition_strategy import (
    ConcreteMultiAcquisitionStrategy,
)
from spectramr.infrastructure.training.strategies.recoverability_vib_strategy import _kl_rate
from spectramr.infrastructure.training.strategies.solver_items_strategy import _nmse
from spectramr.infrastructure.training.strategies.tto_strategy import ConcreteTTOStrategy
from spectramr.infrastructure.training.utils.metric_data_range import registered_psnr
from spectramr.models.losses.elementary import shared_loss


def _same_value_and_grad(new, old, x: torch.Tensor) -> None:
    a = x.clone().requires_grad_(True)
    b = x.clone().requires_grad_(True)
    u, v = new(a), old(b)
    torch.testing.assert_close(u, v)
    torch.testing.assert_close(torch.autograd.grad(u, a)[0], torch.autograd.grad(v, b)[0])


def _sq_gradients(x):
    return (x[..., 1:, :] - x[..., :-1, :]).abs().pow(2).mean() + (
        x[..., :, 1:] - x[..., :, :-1]
    ).abs().pow(2).mean()


def test_total_variation_and_smoothness_keep_values_and_gradients():
    x = torch.randn(3, 2, 7, 9)
    _same_value_and_grad(shared_loss("velocity_smoothness"), _sq_gradients, x)
    mu = torch.complex(torch.randn(3, 7, 9), torch.randn(3, 7, 9))
    _same_value_and_grad(
        lambda m: 0.25 * shared_loss("tv")(m.reshape(-1, 1, 7, 9)),
        lambda m: 0.5 * _sq_gradients(m),
        mu,
    )
    _same_value_and_grad(
        ConcreteMultiAcquisitionStrategy._spatial_smoothness,
        lambda f: (
            (f[..., 1:, :] - f[..., :-1, :]).abs().mean()
            + (f[..., :, 1:] - f[..., :, :-1]).abs().mean()
        ),
        x,
    )


def test_masked_kspace_terms_keep_values_and_gradients():
    y = torch.complex(torch.randn(2, 3, 6, 6), torch.randn(2, 3, 6, 6))
    mask = (torch.rand(2, 1, 6, 6) > 0.5).float()
    pred = y + 0.3 * torch.complex(torch.randn_like(y.real), torch.randn_like(y.real))

    def per_slice(p):
        return ((p - y).abs().pow(2) * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * 3)

    _same_value_and_grad(
        lambda p: KSpaceINRStrategy._dc(p, y, mask).sum(), lambda p: per_slice(p).sum(), pred
    )
    for select in (mask > 0, torch.rand(2, 1, 6, 6)):
        for per_selected in (True, False):

            def old(p, s=select, per_selected=per_selected):
                sq = (p * mask - y * mask).abs().pow(2) * s
                return sq.sum() / s.expand_as(sq).sum() if per_selected else sq.mean()

            _same_value_and_grad(
                lambda p, s=select, ps=per_selected: scored_anchor(p * mask, y * mask, s, ps),
                old,
                pred,
            )


@pytest.mark.parametrize("reduction", ["sum", "mean_per_dim"])
def test_gaussian_kl_matches_the_unclamped_formula_in_range(reduction):
    mu, logvar = torch.randn(3, 2, 4, 4), torch.randn(3, 2, 4, 4)
    per_dim = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0)
    old = per_dim.mean() if reduction == "mean_per_dim" else per_dim.sum() / 3
    torch.testing.assert_close(_kl_rate(mu, logvar, reduction), old)


def test_likelihood_total_stays_in_nats_and_logs_bits_per_dim():
    log_px = torch.tensor([-30.0, -50.0])
    terms = GenerativeTrainingStrategy._likelihood_terms(log_px, 24)
    torch.testing.assert_close(terms["g_total_loss"], -log_px.mean())
    torch.testing.assert_close(terms["loss_nll"], -log_px.mean() / (24 * math.log(2)))


def test_single_item_ratios_match_the_pooled_values():
    value, truth = torch.randn(1, 2, 8, 8) * 1e3, torch.randn(1, 2, 8, 8) * 1e3
    pooled = (value - truth).pow(2).sum() / truth.pow(2).sum()
    torch.testing.assert_close(_nmse(value, truth), pooled)
    torch.testing.assert_close(ConcreteTTOStrategy._normalized_dc_loss(value, truth), pooled)


def test_registered_psnr_scores_each_sample_against_the_run_range():
    config = SimpleNamespace(data=None, validation=None)
    target = torch.rand(2, 16, 16)
    pred = target + torch.tensor([0.01, 0.1]).view(2, 1, 1)
    # Unit range and per-sample averaging: the mean of 40 dB and 20 dB.
    assert float(registered_psnr(config, pred, target, default_range=1.0)) == pytest.approx(
        30.0, abs=1e-3
    )
    declared = SimpleNamespace(data=None, validation=SimpleNamespace(data_range=10.0))
    assert float(registered_psnr(declared, pred, target, default_range=1.0)) == pytest.approx(
        50.0, abs=1e-3
    )


@pytest.mark.parametrize("default", [1.0, torch.tensor([100.0, 100.0])])
def test_registered_psnr_takes_the_default_for_an_unnormalised_target(default):
    config = SimpleNamespace(data=None, validation=None)
    target = 100.0 * torch.randn(2, 1, 16, 16)
    assert torch.isfinite(registered_psnr(config, target + 1.0, target, default_range=default))


def test_registered_psnr_ignores_a_magnitude_contract_on_a_signed_pair(monkeypatch):
    from spectramr.core.metrics.data_range_contract import QuantileScaleContract
    from spectramr.infrastructure.training.utils import metric_data_range

    contract = QuantileScaleContract(quantile=0.99, source="test")
    monkeypatch.setattr(metric_data_range, "scale_contract_from_config", lambda _: contract)
    config = SimpleNamespace(data=None, validation=None)
    target = 100.0 * torch.randn(2, 1, 16, 16)
    assert torch.isfinite(registered_psnr(config, target + 1.0, target, default_range=1.0))
