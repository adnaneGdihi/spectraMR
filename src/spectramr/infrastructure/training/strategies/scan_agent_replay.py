"""The batches a jointly trained mapping network learns from: the last ``size`` rollouts, so one
simulation serves several updates. Not checkpointed: a resume starts empty."""

from __future__ import annotations

from collections import deque
from typing import Any

import torch

from .scan_agent_state import mapped
from .scan_agent_universal import joint_batch

__all__ = ["MapperReplay", "mapper_configs"]


class MapperReplay:
    def __init__(self, size: int) -> None:
        self.batches: deque[tuple[Any, ...]] = deque(maxlen=size)

    def take(
        self, batch: tuple[Any, ...], updates: int, generator: torch.Generator
    ) -> list[tuple[Any, ...]]:
        """``updates`` batches: the new one, then draws from those kept."""
        self.batches.append(batch)
        if updates == 1:
            return [batch]
        picks = torch.randint(len(self.batches), (updates - 1,), generator=generator)
        return [batch, *(self.batches[i] for i in picks.tolist())]


def mapper_configs(objective: Any, roll: Any, generator: torch.Generator) -> list[dict[str, Any]]:
    """The mapping network's updates of one rollout, on the scans acquired."""
    batches = objective.replay.take(
        joint_batch(objective, roll), objective.agent.mapper_updates, generator
    )
    strategy = objective.strategy

    def config(observation: dict[str, Any], truth: dict, request: tuple | None) -> dict[str, Any]:
        def closure() -> torch.Tensor:
            maps = mapped(objective, observation, request)
            losses = strategy._losses_of(
                maps, observation["observed_contrasts"], truth, observation["present"]
            )
            strategy._last_step_metrics["agent_mapper_loss"] = losses["loss_total"].detach()
            return losses["loss_total"]

        return {
            "optimizer": strategy.env.opt_g,
            "closure": closure,
            "model": objective.mapper,
            "name": "generator",
        }

    return [config(*batch) for batch in batches]
