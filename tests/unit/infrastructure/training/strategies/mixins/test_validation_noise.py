"""noise_cov on the validation path: model units from the existing owners, refusal before training."""

from __future__ import annotations

import inspect
import types

import pytest
import torch

from spectramr.data.batch_types import BatchAdapter
from spectramr.infrastructure.physics.m4raw_noise import (
    committed_noise_sigma,
    single_repetition_covariance,
)
from spectramr.infrastructure.training.strategies.mixins import validation_noise
from spectramr.infrastructure.training.strategies.mixins.validation_noise import (
    metrics_needing_noise_cov,
    noise_covariance_refusal,
    validation_noise_covariance,
)

pytestmark = pytest.mark.unit


def _config(
    dc: str | None = None,
    r2r: str | None = None,
    compute=(),
    dataset_type: str = "m4raw",
    model_type: str = "complex_unet",
    processing_mode: str = "none",
) -> types.SimpleNamespace:
    data = types.SimpleNamespace(
        dataset_type=dataset_type,
        target_mode="rep_pair",
        coils=types.SimpleNamespace(processing_mode=processing_mode),
    )
    if r2r is not None:
        data.target_mode, data.r2r_covariance_source = "r2r", r2r
    return types.SimpleNamespace(
        model=types.SimpleNamespace(model_kwargs={}, model_type=model_type),
        physics=types.SimpleNamespace(
            data_consistency={} if dc is None else {"noise_sigma_source": dc}
        ),
        data=data,
        metrics=types.SimpleNamespace(compute=list(compute)),
        validation=types.SimpleNamespace(scoring=types.SimpleNamespace(compute=None)),
    )


def _batch(scale: torch.Tensor | None, slices: int = 6, **extra) -> tuple:
    like = torch.zeros(slices, 8, 4, 4)  # 4 coils, interleaved
    fields = {"input": like, "target": like, **extra}
    if scale is not None:
        fields["kspace_scale"] = scale
    return BatchAdapter.from_dict(fields), like


def _trace_over_c(cov: torch.Tensor) -> torch.Tensor:
    return torch.diagonal(cov, dim1=-2, dim2=-1).real.mean(-1)


def test_a_committed_r2r_batch_reads_the_r2r_owner_in_model_units():
    scale = torch.tensor([10.0, 40.0])  # one per subject, three slices each
    batch, like = _batch(scale)
    cov = validation_noise_covariance(_config(r2r="committed"), batch, like)
    assert cov.shape == (6, 4, 4)
    sigma2 = committed_noise_sigma(scale.repeat_interleave(3), 4, "m4raw").square()
    torch.testing.assert_close(_trace_over_c(cov), sigma2.to(cov.real.dtype), rtol=1e-5, atol=0)
    torch.testing.assert_close(cov[5], (single_repetition_covariance() / 1600.0).to(cov.dtype))


def test_a_self_calibrated_r2r_batch_uses_its_own_noise_covariance():
    own = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0])).to(torch.complex64)
    batch, like = _batch(torch.tensor([2.0]), slices=2, noise_covariance=own[None])
    cov = validation_noise_covariance(_config(r2r="self_calibrated"), batch, like)
    torch.testing.assert_close(cov, (own / 4.0).expand(2, 4, 4).to(cov.dtype))


def test_the_dc_owner_serves_an_arm_that_declares_only_noise_sigma_source():
    batch, like = _batch(torch.tensor([4.0]), slices=2)
    cov = validation_noise_covariance(_config(dc="whitened"), batch, like)
    torch.testing.assert_close(cov, torch.eye(4, dtype=cov.dtype).expand(2, 4, 4) / 16.0)


def test_the_dc_covariance_agrees_with_the_dc_sigma_and_the_committed_matrix():
    """F F^H of the cold-diffusion noise factor: trace/C is sigma^2, the matrix Sigma/s^2."""
    batch, like = _batch(torch.tensor([10.0, 40.0]))
    cov = validation_noise_covariance(_config(dc="committed"), batch, like)
    sigma2 = committed_noise_sigma(torch.tensor([10.0, 40.0]).repeat_interleave(3), 4, "m4raw")
    torch.testing.assert_close(_trace_over_c(cov), sigma2.square(), rtol=1e-5, atol=0)
    torch.testing.assert_close(
        cov[5], (single_repetition_covariance() / 1600.0).to(cov.dtype), rtol=1e-5, atol=1e-7
    )


def test_no_level_or_no_scale_raises():
    batch, like = _batch(torch.tensor([4.0]))
    with pytest.raises(ValueError, match="neither"):
        validation_noise_covariance(_config(), batch, like)
    batch, like = _batch(None)
    with pytest.raises(ValueError, match="kspace_scale"):
        validation_noise_covariance(_config(r2r="committed"), batch, like)


def _shared_path_strategy():
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    return ReconstructionTrainingStrategy


def test_a_disagreeing_double_declaration_is_refused_naming_both_keys():
    cls = _shared_path_strategy()
    refused = noise_covariance_refusal(_config(dc="whitened", r2r="committed"), cls)
    assert "data.r2r_covariance_source" in refused
    assert "physics.data_consistency.noise_sigma_source" in refused
    assert noise_covariance_refusal(_config(dc="committed", r2r="self_calibrated"), cls)
    assert noise_covariance_refusal(_config(dc="committed", r2r="committed"), cls) is None


def test_the_committed_matrix_is_refused_off_m4raw():
    refused = noise_covariance_refusal(
        _config(dc="committed", dataset_type="kspace"), _shared_path_strategy()
    )
    assert "measured on M4Raw" in refused


def test_the_committed_matrix_is_refused_on_remapped_coils():
    refused = noise_covariance_refusal(
        _config(r2r="committed", processing_mode="svd"), _shared_path_strategy()
    )
    assert "processing_mode" in refused


def test_log_compressed_kspace_is_refused_on_the_shared_path(monkeypatch):
    monkeypatch.setattr(validation_noise, "log_scaling_enabled", lambda _c: True)
    assert "log1p" in noise_covariance_refusal(_config(r2r="committed"), _shared_path_strategy())


def test_only_metrics_that_declare_noise_cov_are_selected():
    names = ("psnr", "unobservable_error_fraction", "unobservable_valid_fraction")
    assert metrics_needing_noise_cov(names) == names[1:]


def _health(config, monkeypatch, cls) -> object:
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.infrastructure.validation.config_health_checker import (
        FATAL_HEALTH_CHECKS,
        ConfigHealthChecker,
    )

    monkeypatch.setattr(TrainingStrategyFactory, "get_strategy_class", lambda self, c: cls)
    assert "noise_covariance_supplied" in FATAL_HEALTH_CHECKS
    return ConfigHealthChecker().check_noise_covariance_supplied(config)


def test_the_check_runs_in_the_pre_training_pass():
    """Registered in FATAL_HEALTH_CHECKS is not enough: run_all_checks must call it."""
    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    src = inspect.getsource(ConfigHealthChecker.run_all_checks)
    assert "self.check_noise_covariance_supplied(config)" in src


def test_the_shared_path_accepts_either_owner_and_refuses_neither(monkeypatch):
    cls = _shared_path_strategy()
    wanted = ["psnr", "unobservable_error_fraction"]
    refused = _health(_config(compute=wanted), monkeypatch, cls)
    assert not refused.passed and refused.severity == "error"
    assert _health(_config(r2r="committed", compute=wanted), monkeypatch, cls).passed
    assert _health(_config(dc="committed", compute=wanted), monkeypatch, cls).passed
    assert _health(_config(compute=["psnr"]), monkeypatch, cls).passed


def test_cold_diffusion_passes_with_the_dc_level_and_is_refused_without(monkeypatch):
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

    wanted = ["unobservable_white_fraction"]
    cold = "kspace_cold_diffusion"
    ok = _health(
        _config(dc="whitened", compute=wanted, model_type=cold),
        monkeypatch,
        DiffusionTrainingStrategy,
    )
    assert ok.passed
    refused = _health(
        _config(r2r="committed", compute=wanted, model_type=cold),
        monkeypatch,
        DiffusionTrainingStrategy,
    )
    assert not refused.passed and "DiffusionTrainingStrategy" in refused.message


def test_a_non_cold_diffusion_arm_is_refused_even_with_a_level(monkeypatch):
    """PLANTED: image/latent diffusion never builds noise_cov; the column would vanish."""
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

    refused = _health(
        _config(dc="committed", compute=["unobservable_error_fraction"], model_type="ddpm"),
        monkeypatch,
        DiffusionTrainingStrategy,
    )
    assert not refused.passed and "only k-space cold diffusion" in refused.message


def test_a_strategy_that_never_routes_context_is_refused(monkeypatch):
    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy

    refused = _health(
        _config(dc="committed", compute=["unobservable_error_fraction"]),
        monkeypatch,
        GANTrainingStrategy,
    )
    assert not refused.passed and "never hands" in refused.message


def test_a_routing_fault_context_metrics_routed_reports_is_not_reported_twice(monkeypatch):
    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy

    config = _config(dc="committed")
    config.validation.scoring.compute = ["unobservable_error_fraction"]
    assert _health(config, monkeypatch, GANTrainingStrategy).passed


def test_an_unresolvable_strategy_is_refused_with_its_cause(monkeypatch):
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    def _raise(self, config):
        raise ConfigurationError("no strategy named zz")

    monkeypatch.setattr(TrainingStrategyFactory, "get_strategy_class", _raise)
    result = ConfigHealthChecker().check_noise_covariance_supplied(
        _config(dc="committed", compute=["unobservable_error_fraction"])
    )
    assert not result.passed and "no strategy named zz" in result.message
