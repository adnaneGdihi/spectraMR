"""The shipped M4Raw seat arms on two synthetic slices, through the environment ``train`` builds."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import torch
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.data.axis_exposure import resolve_axes_for
from spectramr.data.batch_types import BatchAdapter
from spectramr.data.volume_types import complex_to_channel_stacked
from spectramr.infrastructure.builders.context import BuilderContext
from spectramr.infrastructure.training.builders import director
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from tests.unit.models.generators.test_solver_seats import C, N, brain
from tests.utils.container_device import container_device

ARMS = Path("experiments/inprogress/reconstruction")


def raw(name: str, root: Path) -> dict[str, Any]:
    """The arm ``solver_seats_<name>_m4raw_r2`` made small."""
    arm = yaml.safe_load((ARMS / f"solver_seats_{name}_m4raw_r2.yaml").read_text())
    arm["model"]["model_kwargs"] |= {"num_cascades": 2, "features": 8, "image_size": [N, N]}
    arm["training"] |= {"device": "cpu", "output_dir": str(root / "out")}
    arm["data"]["loader"]["batch_size"] = 2
    arm["data"]["staging"] = {"mode": "off"}
    arm["data"]["sampling"]["patch_size"] = [N, N, 1]
    arm["logging"]["sinks"]["dir"] = str(root / "logs")
    arm["optimization"]["precision"]["enabled"] = False
    return arm


def settings(arm: dict[str, Any], root: Path) -> TrainingSettings:
    """``arm`` as the CLI loads it."""
    path = root / "arm.yaml"
    path.write_text(yaml.safe_dump(arm))
    return TrainingSettings.from_yaml(str(path))


def batch() -> dict[str, torch.Tensor]:
    """Two undersampled slices of four coils, their maps and the full k-space, as M4Raw serves it."""
    _, maps, kspace, mask = brain()
    return {
        "input": complex_to_channel_stacked(kspace * mask),
        "target": complex_to_channel_stacked(kspace),
        "mask": mask,
        "coil_sensitivities": maps,
    }


class _Data:
    """Stands in for the data builder: the one batch, for training and validation."""

    split_provenance = group_vocabulary = worker_decisions = None
    sampler_overrides = patch_plan = batch_layout_check = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kwargs: self

    def build(self) -> dict[str, Any]:
        return {"train": [batch()], "val": [batch()]}


def environment(given: TrainingSettings, monkeypatch: Any) -> tuple[Any, Any]:
    """``(environment, strategy)`` of the production director, on the batch above."""
    monkeypatch.setattr(director, "DataBuilder", _Data)
    with container_device():
        env = director.TrainingEnvironmentDirector(BuilderContext(config=given)).build_environment(
            with_test_loader=False
        )
    strategy = TrainingStrategyFactory().create_strategy(
        env, logging_service=MagicMock(), metrics_service=MagicMock()
    )
    return env, strategy


def train(env: Any, strategy: Any, given: TrainingSettings) -> torch.Tensor:
    """One step as the loop runs it; returns the loss after its backward pass."""
    one = BatchAdapter.from_dict(env.data_loaders["train"][0], axes=resolve_axes_for(given.data))
    (step,) = strategy.train_step(one, 0, iteration=0, batch_data=one, scaler=None)
    loss = step["closure"]()
    loss.backward()
    return loss.detach()


def validate(given: TrainingSettings, env: Any, strategy: Any) -> dict[str, Any]:
    """The validation pass the training loop runs."""
    from spectramr.pipelines.training.validation.run import _run_validation

    pipeline = SimpleNamespace(
        config=given,
        device=env.device,
        data_loaders=env.data_loaders,
        models=env.models,
        generator=env.generator,
        ema=None,
    )
    return _run_validation(pipeline, strategy, iteration=1, epoch=0, logging_service=None)


__all__ = ["ARMS", "C", "batch", "environment", "raw", "settings", "train", "validate"]
