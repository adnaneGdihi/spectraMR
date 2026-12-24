"""Integration tests for GAN training pipeline."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy
from spectramr.models.losses.gan_loss_library import CompositeGANLoss, WGANLoss


def _gan_settings(tmp_path: Path, clip: bool) -> TrainingSettings:
    """A real, loaded GAN config: the strategy validates its knobs at construction."""
    doc = {
        "config_version": "1.0",
        "metadata": {"name": "gan_integration"},
        "model": {"model_type": "standard_unet", "in_channels": 1, "out_channels": 1},
        "data": {"dataset_type": "synthetic", "loader": {"batch_size": 2, "num_workers": 0}},
        "optimization": {"gradient": {"clip": {"enabled": clip, "value": 1.0}}},
        "run": {"seed": 0, "device": "cpu"},
        "training": {"training_mode": "gan", "output_dir": str(tmp_path)},
        "losses": {
            "policy": {"output_domain": "image"},
            "image_losses": [{"name": "l1", "weight": 1.0}],
            "reconstruction": {"warmup_iterations": 0},
            "gan": {"enable_adversarial": True, "lambda_adv": 1.0, "gan_loss_type": "wgan"},
        },
        "physics": {"data_consistency": {"enabled": False}},
        "logging": {"intervals": {"log": 1}},
    }
    path = tmp_path / "gan.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return TrainingSettings.from_yaml(str(path))


def _gan_env(settings: TrainingSettings) -> MagicMock:
    """Environment with two one-layer models and their optimizers."""
    env = MagicMock()
    env.device = torch.device("cpu")
    env.settings = settings
    env.config = settings
    env.generator = nn.Conv2d(1, 1, 3, padding=1)
    env.discriminator = nn.Conv2d(1, 1, 3, padding=1)
    env.opt_g = torch.optim.Adam(env.generator.parameters())
    env.opt_d = torch.optim.Adam(env.discriminator.parameters())
    # The run's loss stack: settings enable the adversarial term, so the module must exist.
    env.losses = {
        "adversarial": CompositeGANLoss(
            adv_strategy=WGANLoss(),
            perceptual_loss=None,
            lambda_l1=1.0,
            lambda_perceptual=0.0,
            lambda_adv=1.0,
            lambda_feat_match=0.0,
            lambda_gp=0.0,
        )
    }
    return env


def test_gan_training_step_integration(tmp_path: Path) -> None:
    """Verify GAN strategy runs a full training step without error."""
    env = _gan_env(_gan_settings(tmp_path, clip=True))
    state = MagicMock()
    state.device = torch.device("cpu")
    state.config = env.settings

    strategy = GANTrainingStrategy(env=env, state=state)

    batch = {"input": torch.randn(2, 1, 32, 32), "target": torch.randn(2, 1, 32, 32)}

    # ``GANTrainingStrategy.train_step`` returns a list of step descriptors
    # (closures + optimizers + models) instead of a metrics dict.
    step_configs = strategy.train_step(batch, epoch=0)

    assert isinstance(step_configs, list) and step_configs
    names = {cfg["name"] for cfg in step_configs}
    assert "generator" in names
    assert "discriminator" in names
    for cfg in step_configs:
        assert callable(cfg["closure"])
        assert cfg["optimizer"] is not None
        assert cfg["model"] is not None


@pytest.mark.integration
def test_gan_pipeline_execution(tmp_path: Path) -> None:
    """A mini loop: run every closure, step its optimizer, read the recorded metrics."""
    env = _gan_env(_gan_settings(tmp_path, clip=False))
    state = MagicMock()
    state.device = env.device
    state.epoch = 0
    state.config = env.config

    strategy = GANTrainingStrategy(env=env, state=state)

    for _ in range(2):
        batch = {"input": torch.randn(2, 1, 16, 16), "target": torch.randn(2, 1, 16, 16)}
        for cfg in strategy.train_step(batch, epoch=0):
            cfg["optimizer"].zero_grad(set_to_none=True)
            loss = cfg["closure"]()
            assert torch.isfinite(loss).all(), cfg["name"]
            cfg["optimizer"].step()

        metrics = strategy.get_last_metrics()
        assert "g_total_loss" in metrics
        assert "d_total_loss" in metrics
