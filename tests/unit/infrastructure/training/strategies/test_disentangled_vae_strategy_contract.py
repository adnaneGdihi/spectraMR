"""Regression: DisentangledVAETrainingStrategy enforces its generator API contract.

The 2026-05-10 cluster smoke ran ``experiment_55_disentangled_representation``
with ``model_type: sparse_vae`` — which returns a 4-tuple
``(reconstruction, mu, log_var, sparse_z)`` and lacks the
``encode_content`` / ``decode`` API. The strategy used to crash at the
first forward with ``ValueError: too many values to unpack (expected 3)``
at line 229's ``recon_64, mu_64, logvar_64 = generator(...)``.

The hardened contract check raises ``TypeError`` *before* the unpack,
naming both the offending model and the required API — so:

* The error is loud and actionable (CLAUDE.md #9 "no silent fallbacks").
* It fires at strategy setup time conceptually, not after iter 1 of
  training, saving GPU time on the cluster.
* Anyone copy-pasting an old sparse_vae YAML into this strategy now sees
  exactly what to change.

This test exercises the check directly via the bound method on a real
strategy instance built from a minimal mock config — no actual training
takes place.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")

from spectramr.infrastructure.training.loop_state import LoopState  # noqa: E402


def _strategy_with_mock_generator(generator: Any) -> Any:
    """Build a real DisentangledVAETrainingStrategy whose ``env.generator``
    is the supplied mock, skipping the heavy DI bootstrap.
    """
    from spectramr.infrastructure.training.strategies import disentangled_vae_strategy as mod

    strategy = mod.DisentangledVAETrainingStrategy.__new__(
        mod.DisentangledVAETrainingStrategy
    )
    strategy.config = SimpleNamespace(model=SimpleNamespace(model_type="mock"))
    strategy.env = SimpleNamespace(generator=generator)
    strategy.device = torch.device("cpu")
    strategy.loop_state = LoopState()
    strategy._term_weights = {"w_translation": 1.0, "w_anatomy": 1.0, "w_perceptual": 0.0}
    strategy._physics = SimpleNamespace(
        has_physics=True, source="x", vectors=lambda *a: (torch.zeros(1, 4), torch.zeros(1, 4))
    )
    return strategy


def test_strategy_rejects_generator_without_encode_content() -> None:
    """sparse_vae-shaped generator (4-tuple, no encode_content) is rejected."""
    bad_gen = MagicMock(spec=[])  # no methods at all
    strategy = _strategy_with_mock_generator(bad_gen)

    img = torch.randn(2, 1, 16, 16)
    with pytest.raises(TypeError, match=r"requires a generator.*encode_content"):
        # patch the physics-vector registry so the function runs far enough
        # to hit the contract check at line 215-224.
        with patch(
            "spectramr.infrastructure.training.strategies.disentangled_vae_physics."
            "AcquisitionRegistry.get_physics_vector",
            return_value=torch.zeros(1, 4),
        ):
            strategy._compute_losses_impl(img, img, epoch=0)


def test_strategy_rejects_generator_without_decode() -> None:
    """A generator that has ``encode_content`` but not ``decode`` still fails."""
    half_gen = MagicMock(spec=["encode_content"])
    half_gen.encode_content = MagicMock(return_value=torch.randn(2, 32, 4, 4))
    strategy = _strategy_with_mock_generator(half_gen)

    img = torch.randn(2, 1, 16, 16)
    with pytest.raises(TypeError, match=r"requires a generator.*encode_content"):
        with patch(
            "spectramr.infrastructure.training.strategies.disentangled_vae_physics."
            "AcquisitionRegistry.get_physics_vector",
            return_value=torch.zeros(1, 4),
        ):
            strategy._compute_losses_impl(img, img, epoch=0)


def test_anatomy_reduction_reaches_the_built_criterion(monkeypatch):
    from spectramr.config.schemas.training.disentangled_vae import DisentangledVAEConfig
    from spectramr.infrastructure.training.strategies import disentangled_vae_strategy as mod

    monkeypatch.setattr(mod.DisentangledVAETrainingStrategy, "_verify_strategy_config", lambda s: None)
    monkeypatch.setattr(mod.DisentangledVAETrainingStrategy, "_log_config_features", lambda s, svc: None)
    monkeypatch.setattr(mod.DisentangledVAETrainingStrategy, "logging_service", None, raising=False)
    monkeypatch.setattr(mod, "resolve_physics_axis", lambda c: SimpleNamespace(source="x", contrasts=()))
    monkeypatch.setattr(mod, "UnifiedReconstructionLossComputer", lambda **kw: None)

    def build(block):
        s = mod.DisentangledVAETrainingStrategy.__new__(mod.DisentangledVAETrainingStrategy)
        s.device = torch.device("cpu")
        s.config = SimpleNamespace(training=SimpleNamespace(disentangled_vae=block))
        s._setup_strategy_specific_components()
        return s._anatomy_criterion

    a, b = torch.zeros(2, 3), torch.ones(2, 3)
    assert build(None).reduction == "mean" and build(None)(a, b).item() == 1.0
    summed = build(DisentangledVAEConfig(anatomy_reduction="sum"))
    assert summed.reduction == "sum" and summed(a, b).item() == 6.0
