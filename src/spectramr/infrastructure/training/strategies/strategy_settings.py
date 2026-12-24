"""The one reader of the typed blocks a strategy owns outside the model constructor.

``training.disentangled``, ``training.disentangled_diffusion`` and ``training.guided_sr`` replace
the ``model.model_kwargs`` keys those strategies read by string (Article 8.3; the legacy
placements are refused by ``model_kwarg_relocations``). An arm that omits its block gets the
schema defaults, so the defaults live in the schema alone.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from spectramr.config.schemas.training.disentangled import DisentangledConfigSchema
from spectramr.config.schemas.training.disentangled_diffusion import (
    DisentangledDiffusionConfigSchema,
)
from spectramr.config.schemas.training.guided_sr import GuidedSRConfigSchema

__all__ = ["STRATEGY_BLOCKS", "refuse_strategy_blocks_without_their_strategy", "strategy_block"]

#: ``{training.<block>: its schema}``; the owning strategy names the block in ``settings_block``.
STRATEGY_BLOCKS: dict[str, type[BaseModel]] = {
    "disentangled": DisentangledConfigSchema,
    "disentangled_diffusion": DisentangledDiffusionConfigSchema,
    "guided_sr": GuidedSRConfigSchema,
}


def strategy_block(config: Any, name: str) -> Any:
    """The arm's ``training.<name>`` block, or the schema defaults when it declares none."""
    training = getattr(config, "training", None)
    block = getattr(training, name, None)
    return STRATEGY_BLOCKS[name]() if block is None else block


def refuse_strategy_blocks_without_their_strategy(config: Any, strategy_cls: type) -> None:
    """Raise when a block is declared that ``strategy_cls`` (its ``settings_block``) does not read."""
    training = getattr(config, "training", None)
    for name in STRATEGY_BLOCKS:
        if getattr(training, name, None) is None:
            continue
        if getattr(strategy_cls, "settings_block", None) != name:
            raise ValueError(
                f"training.{name} is read only by the strategy that declares "
                f"settings_block = {name!r}, but the arm resolves to {strategy_cls.__name__}. "
                "Remove the block or select that strategy."
            )
