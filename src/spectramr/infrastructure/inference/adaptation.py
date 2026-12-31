"""Test-time adaptation at inference: a few gradient steps on one item's own measured k-space.

The weights are changed in place and put back after the item, whatever happens, so an item never
sees another one's adaptation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import torch

from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig
from spectramr.core.seed_lookup import fixed_seed
from spectramr.core.seeding import generator_from_seed
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.optimizer_registry import create_optimizer

__all__ = ["ItemAdapter"]

#: ``objective(generator) -> scalar``; the generator draws the splits of one that withholds samples.
Objective = Callable[[torch.Generator], torch.Tensor]


class ItemAdapter:
    """Adapts ``model`` to one item at a time and records what it did.

    Raises:
        ConfigurationError: ``config.parameters`` names no trainable parameter.
    """

    def __init__(self, model: torch.nn.Module, config: InferenceAdaptationConfig) -> None:
        self.model, self.config = model, config
        wanted = config.parameters
        named = [
            (n, p) for n, p in model.named_parameters() if p.is_floating_point() or p.is_complex()
        ]
        chosen = [(n, p) for n, p in named if wanted is None or any(w in n for w in wanted)]
        if unmatched := [w for w in wanted or () if not any(w in n for n, _ in chosen)]:
            raise ConfigurationError(
                f"adaptation: no parameter name contains {unmatched}; the names are like "
                f"{[n for n, _ in named[:5]]}"
            )
        if not chosen:
            raise ConfigurationError("adaptation: the network has no parameter to adapt")
        self.adapted = [p for _, p in chosen]
        #: One row an item: its name and the objective before and after the steps.
        self.items: list[dict[str, Any]] = []

    @contextmanager
    def on(self, item: str, objective: Objective) -> Generator[None]:
        """The weights adapted to ``item`` inside the block, the checkpoint's after it."""
        every = list(self.model.parameters())
        flags = [p.requires_grad for p in every]
        state = [*self.adapted, *self.model.buffers()]
        kept = [t.detach().clone() for t in state]
        try:
            for p in every:
                p.requires_grad_(False)
            for p in self.adapted:
                p.requires_grad_(True)
            self._steps(item, objective)
            yield
        finally:
            with torch.no_grad():
                for tensor, value in zip(state, kept, strict=True):
                    tensor.copy_(value)
            for p, flag in zip(every, flags, strict=True):
                p.requires_grad_(flag)
                p.grad = None

    def _steps(self, item: str, objective: Objective) -> None:
        # Every item draws the same splits, so its result does not depend on the items before it.
        seed = fixed_seed("spectra_tta_split")
        draws = generator_from_seed(seed)
        optimizer = create_optimizer("adam", self.adapted, lr=self.config.learning_rate)
        with torch.enable_grad():
            for step in range(self.config.steps):  # at least one
                optimizer.zero_grad(set_to_none=True)
                loss = objective(draws)
                if step == 0:
                    before = loss.detach()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            after = objective(generator_from_seed(seed))
        first, last = torch.stack([before, after]).tolist()  # the item's one host read
        if not (math.isfinite(first) and math.isfinite(last)):
            raise ValueError(f"adaptation to {item}: the objective went from {first} to {last}")
        self.items.append({"item": item, "objective_before": first, "objective_after": last})

    def provenance(self) -> dict[str, Any]:
        return {
            **self.config.model_dump(mode="json"),
            "adapted_values": sum(p.numel() for p in self.adapted),
            "weights": "restored after every item",
            "items": self.items,
        }
