"""Weights the config asks to start the generator from, loaded before the parallel wrap: a sharded
network holds no whole tensor to copy into, and an engine copies the weights when it is built."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from spectramr.infrastructure.checkpointing.frozen import FrozenWeights, load_frozen

__all__ = ["load_scan_agent_mapper"]


def load_scan_agent_mapper(
    config: Any, generator: nn.Module, device: torch.device
) -> FrozenWeights | None:
    """``training.multi_parameter.scan_agent.mapper`` into ``generator``; None without the block.

    The parameters keep ``requires_grad``, which the optimizer builder reads; the strategy freezes
    what it does not train.
    """
    training = getattr(config, "training", None)
    agent = getattr(getattr(training, "multi_parameter", None), "scan_agent", None)
    if agent is None:
        return None
    trained = [p for p in generator.parameters() if p.requires_grad]
    weights = load_frozen(
        generator,
        Path(agent.mapper.checkpoint),
        "generator",
        device,
        training_people=agent.mapper.training_people,
        sha256=agent.mapper.sha256,
    )
    for param in trained:
        param.requires_grad_(True)
    return weights
