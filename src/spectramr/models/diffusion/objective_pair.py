"""What a generator that owns its training objective hands the diffusion loss pass."""

from __future__ import annotations

from typing import NamedTuple

import torch


class ObjectivePair(NamedTuple):
    """One training step of a generator with ``owns_training_objective = True``."""

    prediction: torch.Tensor
    target: torch.Tensor
    model_input: torch.Tensor
    timesteps: torch.Tensor
    #: False for a velocity or noise pair, which PSNR and SSIM must not score.
    is_image: bool = True


def concat_condition(
    x: torch.Tensor, condition: torch.Tensor | None, condition_channels: int
) -> torch.Tensor:
    """``x`` with the condition appended as channels, as many as the network was built for."""
    given = 0 if condition is None else condition.shape[1]
    if given != condition_channels:
        raise ValueError(
            f"the network was built for {condition_channels} condition channels and received {given}."
        )
    return x if condition is None else torch.cat([x, condition], dim=1)


__all__ = ["ObjectivePair", "concat_condition"]
