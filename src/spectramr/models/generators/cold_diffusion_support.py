"""Support of the cold-diffusion generator: its config record and denoiser signature probe."""

from __future__ import annotations

import inspect
from dataclasses import dataclass

from torch import nn


@dataclass
class ColdDiffusionGeneratorConfig:
    """Configuration for Cold Diffusion Generator parameters."""

    timesteps: int = 1000
    beta_schedule: str = "linear"
    device: str | None = None
    degradation_type: str = "noise"
    cold_schedule: str = "linear"
    restoration_steps: int = 1


def _denoiser_capabilities(model: nn.Module) -> tuple[bool, bool]:
    """Whether ``model`` uses a timestep and a ``cond``.

    A declared ``consumes_time`` / ``consumes_cond`` wins over the signature, because a
    forward can accept an argument it discards (UNet takes ``cond`` and drops it).
    """
    params = list(inspect.signature(model.forward).parameters.values())
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    takes_time = bool(getattr(model, "consumes_time", len(positional) >= 2))
    takes_cond = bool(getattr(model, "consumes_cond", len(positional) >= 3))
    return takes_time, takes_cond
