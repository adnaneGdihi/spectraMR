"""Hand the ``unit_gain`` loss the generator's forward on a changed input."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.infrastructure.physics.measurement_corruption import acquired_support

__all__ = ["change_forward_context"]

UNIT_GAIN_LOSS = "unit_gain"


def change_forward_context(
    losses: Mapping[str, Any],
    model_config: Any,
    model_input: torch.Tensor,
    generate: Callable[[torch.Tensor], torch.Tensor],
) -> dict[str, Any]:
    """``{"change_forward": ...}`` when the arm declares ``unit_gain``, else empty."""
    if UNIT_GAIN_LOSS not in losses:
        return {}
    if model_config.input_type != "kspace" or model_config.output_type != "kspace":
        raise ValueError(
            "unit_gain injects a change in k-space and reads it in k-space; this arm's model maps "
            f"{model_config.input_type!r} to {model_config.output_type!r}."
        )

    def change_forward(change: torch.Tensor) -> torch.Tensor:
        change = change * acquired_support(model_input)[0]
        return generate(
            model_input
            + (change if torch.is_complex(model_input) else as_interleaved(change)).to(
                model_input.dtype
            )
        )

    return {"change_forward": change_forward}
