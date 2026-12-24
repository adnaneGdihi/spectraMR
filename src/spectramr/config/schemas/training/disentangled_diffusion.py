"""``training.disentangled_diffusion``: the loss weights of ``DisentangledDiffusionStrategy``.

Both weights scale terms the strategy computes inline (noise MSE, Bloch data consistency), so
neither has a ``losses`` list entry to live in.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["DisentangledDiffusionConfigSchema"]


class DisentangledDiffusionConfigSchema(BaseModel):
    """Inline loss weights of ``DisentangledDiffusionStrategy``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lambda_noise: float = Field(
        default=1.0, ge=0.0, description="Weight of the noise-prediction MSE."
    )
    noise_reduction: Literal["mean", "sum"] = Field(
        default="mean",
        description="Reduction of the noise-prediction MSE. `none` is not accepted: the term "
        "is weighted and summed as a scalar.",
    )
    lambda_bloch_dc: float = Field(
        default=0.0,
        ge=0.0,
        description="Weight of the Bloch data-consistency term; > 0 needs a tissue-map "
        "generator, so the strategy raises on it for an image-space denoiser.",
    )
