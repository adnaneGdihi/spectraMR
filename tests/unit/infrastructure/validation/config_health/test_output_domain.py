"""``model_loss_output_domain`` and the losses a strategy computes on its own tensors."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest

from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker
from spectramr.models.reconstruction import unet  # noqa: F401 - registers the model


class _Owner:
    required_losses: ClassVar[dict[str, str]] = {"embedding_prediction": "latent_losses"}


@pytest.mark.parametrize(
    ("names", "passes"),
    [(["embedding_prediction"], True), (["embedding_prediction", "l1"], False), ([], False)],
)
def test_only_an_arm_of_own_losses_may_name_another_domain(monkeypatch, names, passes) -> None:
    monkeypatch.setattr(
        ConfigHealthChecker, "_resolve_strategy_class", staticmethod(lambda config: _Owner)
    )
    losses = SimpleNamespace(
        policy=SimpleNamespace(output_domain="latent"),
        latent_losses=[SimpleNamespace(name=n, weight=1.0, enabled=True) for n in names],
    )
    config = SimpleNamespace(model=SimpleNamespace(model_type="configurable_unet"), losses=losses)
    assert ConfigHealthChecker().check_model_loss_output_domain(config).passed is passes
