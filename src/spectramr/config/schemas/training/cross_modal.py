"""``training.diffusion.cross_modal``: source-modality conditioning of XDiffusion."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from spectramr.config.schemas.strictness import StrictSchema


class CrossModalConfig(StrictSchema):
    """Read by ``XDiffusionTrainingStrategy._setup_cross_modal_conditioning``."""

    enabled: bool = Field(
        default=True, description="Condition the generator on the source modality."
    )
    condition_encoder: Literal["conv"] = Field(
        default="conv", description="Encoder mapping the source image to the conditioning map."
    )
    condition_embedding_dim: int = Field(
        default=64, ge=1, description="Channels of the conditioning map."
    )
    source_modality: str | None = Field(default=None, description="Label of the source modality.")
    target_modalities: list[str] = Field(
        default_factory=list, description="Target contrast labels."
    )
    num_contrasts: int | None = Field(
        default=None, ge=1, description="Target count; defaults to len(target_modalities) or 1."
    )


__all__ = ["CrossModalConfig"]
