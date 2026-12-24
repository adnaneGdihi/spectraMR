"""Diffusion objective configuration block."""

from pydantic import BaseModel, Field

from ..base import (
    DiffusionObjectiveConfig,
    LatentObjectiveConfig,
    ReconstructionObjectiveConfig,
)


class DiffusionObjectiveConfigSchema(BaseModel):
    """Diffusion-specific objectives configuration.

    Only includes objectives relevant to diffusion training.
    """

    model_config = {
        "protected_namespaces": (),
        "extra": "forbid",
        "frozen": True,
    }

    # Only include relevant objectives for diffusion
    reconstruction: ReconstructionObjectiveConfig = Field(
        default_factory=ReconstructionObjectiveConfig
    )
    diffusion: DiffusionObjectiveConfig = Field(default_factory=DiffusionObjectiveConfig)
    latent: LatentObjectiveConfig = Field(default_factory=LatentObjectiveConfig)


__all__ = ["DiffusionObjectiveConfigSchema"]
