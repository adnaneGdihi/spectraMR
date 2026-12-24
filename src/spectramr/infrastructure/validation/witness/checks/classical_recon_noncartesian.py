"""What a ``classical_recon`` arm must declare to solve samples off the grid.

The loader serves its own coil maps, geometry and reference image, so the rules about masks, map
stores and metric transforms do not apply. What the method needs and the loader does not serve is the
constructor's refusal (``model_kwarg_refusals``).
"""

from __future__ import annotations

from typing import Any

from spectramr.data.plane_spec.noncartesian_options import noncartesian_defects
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating
from spectramr.models.generators.classical_recon_noncartesian import SAMPLES_ROUTE, off_grid

__all__ = ["samples_defects"]


def samples_defects(settings: Any, meta: dict[str, Any]) -> list[tuple[str, str]] | None:
    """The defects of an arm with an off-grid method or on the samples route; ``None`` for any other."""
    name, route = meta["name"], settings.data.dataset_type
    if not off_grid(meta) and route != SAMPLES_ROUTE:
        return None
    if route != SAMPLES_ROUTE:
        message = f"{name} reads samples off the grid: set data.dataset_type: {SAMPLES_ROUTE}, not {route!r}."
        return [("data.dataset_type", message)]
    if not off_grid(meta):
        message = f"{name} solves on a grid, and data.dataset_type: {SAMPLES_ROUTE} serves samples off it."
        return [("model.model_kwargs.method", message)]
    out = noncartesian_defects(settings.data)
    from spectramr.infrastructure.training.strategies.noncartesian_recon_strategy import (
        NonCartesianReconStrategy,
    )

    strategy, refusal = strategy_class_tolerating(settings, tolerate=(ConfigurationError,))
    if strategy is None or not issubclass(strategy, NonCartesianReconStrategy):
        out.append(
            (
                "training.strategy_class",
                f"{name} on {SAMPLES_ROUTE} is run and scored by NonCartesianReconStrategy; this "
                f"arm resolves {refusal or strategy.__name__}.",
            )
        )
    return out
