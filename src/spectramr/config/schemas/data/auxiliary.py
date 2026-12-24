"""Latent-diffusion, coordinate-emission and meta-learning blocks."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LatentDiffusionConfigSchema(BaseModel):
    """Lazy-encode wrapper for latent diffusion stage-2 training.

    When enabled, the data layer wraps the inner loader so that every
    sample is passed through a frozen stage-1 encoder (loaded from
    ``stage1_checkpoint``) before being yielded. The model sees
    latents, not raw images.

    Optional disk cache: when ``cache_dir`` is set, the encoded latents
    are persisted on first encounter and reloaded on subsequent epochs —
    avoids redundant forward passes through the stage-1 encoder.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False, the inner loader yields "
        "raw images (preserves pre-Phase-4f behavior).",
    )
    stage1_checkpoint: str | None = Field(
        default=None,
        description="Path to the frozen stage-1 VAE / VQ-VAE checkpoint. "
        "Required when enabled. The wrapper instantiates the encoder, "
        "moves it to the dataset's device, and freezes weights.",
    )
    latent_key: str = Field(
        default="latent",
        description="Batch dict key under which encoded latents are stored. "
        "The original image stays under ``input`` for downstream losses.",
    )
    cache_dir: str | None = Field(
        default=None,
        description="When set, encoded latents are cached to disk under "
        "this directory keyed by sample hash. None disables caching.",
    )

    @model_validator(mode="after")
    def validate_checkpoint_when_enabled(self) -> "LatentDiffusionConfigSchema":
        if self.enabled and self.stage1_checkpoint is None:
            raise ValueError(
                "latent_diffusion.enabled=true requires "
                "latent_diffusion.stage1_checkpoint to point at a frozen "
                "stage-1 encoder checkpoint."
            )
        return self


class CoordinateEmissionConfigSchema(BaseModel):
    """Append a normalized coordinate grid to every batch.

    Used by implicit neural representation (INR) models, coordinate-MLPs,
    and any architecture that conditions on spatial position. The
    transform adds two batch keys:

    - ``coords``       : Tensor of normalized coordinates in [-1, 1].
    - ``coord_resolution`` : Tuple recording the grid resolution.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False, no coords are emitted.",
    )
    normalize: bool = Field(
        default=True,
        description="When True (default), coords are in [-1, 1] per axis. "
        "When False, coords are raw integer voxel indices.",
    )
    include_batch_dim: bool = Field(
        default=True,
        description="When True, coords have shape (B, ndim, *spatial); "
        "when False, (ndim, *spatial). True is more model-friendly.",
    )


class MetaLearningConfigSchema(BaseModel):
    """Meta-learning task-sampling config (Amendment J)."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    enabled: bool = Field(
        default=False,
        description="Master toggle. When False, the wrapper is bypassed.",
    )
    support_size: int = Field(
        default=4,
        ge=1,
        description="Number of examples in the support set per task.",
    )
    query_size: int = Field(
        default=4,
        ge=1,
        description="Number of examples in the query set per task.",
    )
    tasks_per_epoch: int = Field(
        default=100,
        ge=1,
        description="Virtual epoch length (number of meta-tasks per epoch).",
    )
    task_params: dict[str, list[Any]] = Field(
        default_factory=dict,
        description="Task-sampling parameters (e.g. "
        "{'acceleration_factors': [2, 4, 8, 16]}). Consumed by the "
        "underlying MetaLearningDataset.",
    )
