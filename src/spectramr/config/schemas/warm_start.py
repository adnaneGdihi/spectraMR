"""``model.warm_start``: the weights a training build loads into the generator it constructs.

``ModelBuilder`` reads the block through
:func:`spectramr.infrastructure.builders.warm_start.resolve_warm_start`.
``vae_checkpoint_path`` and ``freeze_vae`` also reach a constructor that names them.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["WarmStartConfigSchema"]


class WarmStartConfigSchema(BaseModel):
    """A stage-1 autoencoder, a pretrained backbone and a trained mean, loaded after construction."""

    model_config = {"extra": "forbid", "frozen": True}

    vae_checkpoint_path: str | None = Field(
        default=None,
        strict=True,
        description="Stage-1 autoencoder checkpoint loaded into the generator's "
        "load_autoencoder_state (latent diffusion, latent flow, latent regression).",
    )
    freeze_vae: bool = Field(
        default=True,
        strict=True,
        description="Freeze the stage-1 autoencoder after loading it; a constructor that "
        "names freeze_vae (the pretrained SD-VAE adapter) also receives it.",
    )
    backbone_checkpoint: str | None = Field(
        default=None,
        strict=True,
        description="Stage-1 network checkpoint loaded through the generator's "
        "load_backbone_state (frozen_backbone_with_head).",
    )
    mean_checkpoint: str | None = Field(
        default=None,
        strict=True,
        description="Checkpoint of the trained mean network the Noise2Noise 'direction_pair' "
        "strategy loads into posterior_direction_head's mean child (policy exact).",
    )
