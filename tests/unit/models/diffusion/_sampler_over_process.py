"""Build a reverse sampler over a stub denoiser that carries no forward process.

``PhysicsInformedColdDiffusion`` refuses a model without ``kspace_process``: it
reuses the process the model trained against and builds none of its own. A unit
test whose denoiser is a bare stub attaches one here, built from the same three
scalars the sampler used to build it from (``num_timesteps``, ``max_acceleration``,
``center_fraction``, with the old 8.0 / 0.0325 defaults), so the test's ladder is
unchanged and stated where it is made.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.models.diffusion.kspace_process import (
    KSpaceUndersamplingProcess,
    PhysicsInformedColdDiffusion,
)


def with_process(
    model: torch.nn.Module,
    num_timesteps: int,
    max_acceleration: float = 8.0,
    center_fraction: float = 0.0325,
) -> torch.nn.Module:
    """``model`` with a ``kspace_process`` attached, unless it already carries one."""
    if not isinstance(getattr(model, "kspace_process", None), KSpaceUndersamplingProcess):
        model.kspace_process = KSpaceUndersamplingProcess(
            num_timesteps=num_timesteps,
            max_acceleration=max_acceleration,
            center_fraction=center_fraction,
        )
    return model


def sampler_over(
    model: torch.nn.Module,
    num_timesteps: int,
    max_acceleration: float | None = None,
    center_fraction: float | None = None,
    **kwargs: Any,
) -> PhysicsInformedColdDiffusion:
    """The sampler over ``model``; a bare stub gets its process attached first.

    Same arguments as the sampler. A model that already carries a process is passed
    through untouched, so this is the direct constructor for it.
    """
    with_process(
        model,
        num_timesteps,
        8.0 if max_acceleration is None else max_acceleration,
        0.0325 if center_fraction is None else center_fraction,
    )
    return PhysicsInformedColdDiffusion(
        model=model,
        num_timesteps=num_timesteps,
        max_acceleration=max_acceleration,
        center_fraction=center_fraction,
        **kwargs,
    )
