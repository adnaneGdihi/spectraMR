"""Build a real experiment arm's training strategy around a stand-in generator, on CPU.

The config, the declared adapter chains, the losses and the strategy class all come from
the arm's YAML through the production builders; only the network is replaced, so a test
can run ``train_step`` and ``validation_step`` without building a model.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]


class OracleGenerator(nn.Module):
    """Returns ``answer`` whatever it is fed, and records each input.

    ``answer`` is the clean target in the model's output representation, so a correct
    pipeline scores it at zero loss. ``use_dc`` stands in for the real generator's DC layer.
    """

    def __init__(self, kspace_process: Any = None) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
        self.kspace_process = kspace_process
        self.answer: torch.Tensor | None = None
        self.seen: list[torch.Tensor] = []
        self.use_dc = True

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        self.seen.append(x.detach().clone())
        assert self.answer is not None, "set the oracle answer before calling the step"
        return self.answer + 0 * self.w * x.abs().sum()


def phantom(batch: int = 2, height: int = 32, width: int = 24) -> torch.Tensor:
    """An off-centre, asymmetric magnitude image ``[B, 1, H, W]``; a flip of it differs."""
    yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    img = (((yy - 14) / 10.0) ** 2 + ((xx - 11) / 7.0) ** 2 < 1).float()
    img[3:7, 2:6] = 2.0
    gen = torch.Generator().manual_seed(0)
    return img[None, None].repeat(batch, 1, 1, 1) + 0.01 * torch.rand(
        batch, 1, height, width, generator=gen
    )


@contextlib.contextmanager
def strategy_services(log_dir: Path) -> Iterator[Any]:
    """A fresh DI container with the services a strategy constructor resolves; yields the logger."""
    import spectramr.infrastructure.di.di_container as di_module
    from spectramr.domain.interfaces.checkpoint_service_interface import ICheckpointService
    from spectramr.domain.interfaces.service_interfaces import (
        ILoggingService,
        IMetricsService,
    )
    from spectramr.infrastructure.checkpointing.facade import CheckpointStore
    from spectramr.infrastructure.services.metrics_tracker import MetricsTracker
    from tests.utils.logging_service import make_logging_service

    previous = di_module._global_container
    di_module._global_container = None
    container = di_module.init_container()
    logging_service = make_logging_service(str(log_dir))
    container.register(ILoggingService, logging_service)
    container.register(ICheckpointService, CheckpointStore)
    container.register(
        IMetricsService, MetricsTracker(output_dir=str(log_dir), save_images=False, device="cpu")
    )
    try:
        yield logging_service
    finally:
        di_module._global_container = previous


def build_arm_strategy(arm: str, logging_service: Any) -> tuple[Any, OracleGenerator]:
    """The arm's strategy, built by the production factory around an :class:`OracleGenerator`."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
    from spectramr.infrastructure.training.builders.loss_builder import LossBuilder
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.infrastructure.validation.witness.checks.schedule_certification_common import (
        build_process_from_config,
    )

    path = REPO_ROOT / arm
    config = TrainingSettings.from_yaml(str(path))
    generator = OracleGenerator(build_process_from_config(yaml.safe_load(path.read_text())))
    losses = (
        LossBuilder(config, "cpu")
        .build_reconstruction_losses()
        .build_adversarial_losses()
        .build_physics_losses()
        .build_regularization_losses()
        .validate()
        .build()
    )
    env = TrainingEnvironment.from_components(
        config=config,
        models={"generator": generator},
        optimizers={"opt_g": torch.optim.SGD(generator.parameters(), lr=0.0)},
        losses=losses,
        device="cpu",
    )
    strategy = TrainingStrategyFactory().create_strategy(env, logging_service=logging_service)
    return strategy, generator


def train_step_loss(strategy: Any, image: torch.Tensor) -> torch.Tensor:
    """Run one ``train_step`` on ``(image, image)`` and return the generator loss."""
    configs = strategy.train_step(
        (image, image), epoch=0, input_batch=image.clone(), target_batch=image.clone()
    )
    out = configs[-1]["closure"]()
    return (out[0] if isinstance(out, tuple) else out).detach()
