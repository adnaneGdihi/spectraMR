"""The step and constructor bodies moved out of ``equivariant_imaging_strategy``."""

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.equivariant_imaging_init import configure
from spectramr.infrastructure.training.strategies.equivariant_imaging_step import validation_loss


def test_validation_loss_needs_measurement_and_mask() -> None:
    with pytest.raises(ValueError, match="measured_kspace/mask"):
        validation_loss(SimpleNamespace(), torch.zeros(1), torch.zeros(1), {}, None)


def test_configure_robust_requires_noise_estimate(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies import equivariant_imaging_init as init

    monkeypatch.setattr(init, "model_domains", lambda config: (False, False))
    monkeypatch.setattr(
        "spectramr.infrastructure.training.strategy_factory.declared_strategy_key",
        lambda config: "equivariant_imaging",
    )
    cfg = SimpleNamespace(
        group="dihedral",
        alpha_equivariance=1.0,
        n_group_samples=1,
        robust_correction=True,
        noise_model="gaussian",
        n_coils=1,
        multicoil_operator=False,
        noise_std_estimate=None,
        measurement_target="self",
        anchor_mask="input",
        anchor_normalization="all",
        equivariance_target="full",
        split_seed=0,
    )
    strategy = SimpleNamespace(config=SimpleNamespace())
    with pytest.raises(ValueError, match="noise_std_estimate"):
        configure(strategy, cfg)
