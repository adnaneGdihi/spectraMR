"""The checkpoint-op scoring forward refuses what ``forward(x)`` cannot serve, building nothing."""

from pathlib import Path

import pytest
from torch import nn

from spectramr.config.settings import TrainingSettings
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.checkpoint_ops import runner_io as io
from spectramr.infrastructure.checkpoint_ops.scoring_refusals import refuse_unscorable
from spectramr.infrastructure.inference import inference_factory

ROOT = Path(__file__).resolve().parents[4]


def test_a_kspace_normalized_cold_arm_is_refused_before_any_strategy_is_built(monkeypatch):
    """Without the loader scale the strategy cannot invert, and the targets are normalized."""

    arm = ROOT / "experiments/inprogress/kspace_filling/phase5_transformers/experiment_11_c5.yaml"
    settings = TrainingSettings.from_yaml(str(arm))
    monkeypatch.setattr(
        inference_factory.InferenceStrategyFactory,
        "create",
        lambda *a, **k: pytest.fail("a strategy was built"),
    )
    with pytest.raises(ConfigurationError, match=r"checkpoint-op scoring forward.*kspace_scale"):
        io.scoring_forward(settings, nn.Identity(), "cpu")


def test_a_diffusion_family_arm_is_refused_before_any_strategy_is_built(monkeypatch):
    """forward(x) carries no conditioning, so even a servable infer arm is unscorable here."""

    arm = ROOT / "experiments/inprogress/diffusion/experiment_59_pixel_ddpm_baseline.yaml"
    settings = TrainingSettings.from_yaml(str(arm))
    monkeypatch.setattr(
        inference_factory.InferenceStrategyFactory,
        "create",
        lambda *a, **k: pytest.fail("a strategy was built"),
    )
    with pytest.raises(ConfigurationError, match=r"diffusion-family arm.*no conditioning"):
        io.scoring_forward(settings, nn.Identity(), "cpu")


def test_a_reconstruction_family_passes_through_unchanged():
    assert refuse_unscorable(None, "reconstruction") == "reconstruction"
