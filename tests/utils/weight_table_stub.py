"""A real ``LossWeightTable`` from a ``{name: weight}`` map, for strategy stubs that fold."""

from __future__ import annotations

from types import SimpleNamespace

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
