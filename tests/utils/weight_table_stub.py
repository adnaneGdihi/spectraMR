"""A real ``LossWeightTable`` from a ``{name: weight}`` map, for strategy stubs that fold."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from spectramr.models.losses.weights import LossWeightTable, build_loss_weight_table


def weight_table(
    weights: dict[str, float], window: int = 0, gated: list[str] | None = None
) -> LossWeightTable:
    """``image_losses`` entries at ``weights``; warm-up ``window`` over ``gated`` (None: legacy)."""
    return build_loss_weight_table(
        SimpleNamespace(
            image_losses=[{"name": n, "weight": w} for n, w in weights.items()],
            reconstruction=SimpleNamespace(warmup_iterations=window, warmup_losses=gated),
        )
    )


def declared(**weights: float) -> SimpleNamespace:
    """A ``losses`` block whose ``image_losses`` hold ``weights``, past the warm-up window."""
    return SimpleNamespace(
        image_losses=[
            SimpleNamespace(name=n, weight=w, enabled=True, role="target", kwargs={})
            for n, w in weights.items()
        ],
        reconstruction=SimpleNamespace(warmup_iterations=0, warmup_losses=None),
    )


def declare(strategy: Any, **weights: float) -> Any:
    """``strategy`` with ``weights`` added to the loss table its config resolved to."""
    bound = vars(strategy).keys() & {"_loss_weight_table", "config"}
    table = strategy._weight_table if bound else weight_table({})
    strategy._loss_weight_table = LossWeightTable(
        {**table, **weight_table(weights)},
        warmup_iterations=table.warmup_iterations,
        warmup_losses=table.warmup_losses,
    )
    return strategy


def weighted_computer(**weights: float) -> SimpleNamespace:
    """The weight reads the step engine makes on a loss computer; ``weights`` are declared."""
    return SimpleNamespace(
        weight_table=weight_table(weights),
        scheduled_weights={},
        applied_weight=lambda name, **_: weights.get(name, 0.0),
    )
