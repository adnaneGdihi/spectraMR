"""The patch queue's settings, resolved from ``data`` once per build and read by both queue builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spectramr.config.schemas.data import PREFETCH_AUTO, validate_prefetch_factor
from spectramr.core.dataloader_workers import (
    DEFAULT_MULTIPROCESSING_CONTEXT,
    DEFAULT_WORKER_TIMEOUT_S,
    WorkerOptions,
    resolve_worker_options,
)
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.loader_plan import train_sampler_shuffle
from spectramr.data.plane_spec.patch_plan import resolved_loader_patch

__all__ = ["TorchIOQueueConfig"]


@dataclass
class TorchIOQueueConfig:
    """Configuration for TorchIO Queue pipeline.

    Attributes:
        queue_length: Maximum number of patches in queue (memory limit)
            Higher = more memory used but less I/O blocking
            Typical: 128-512 depending on patch size and RAM

        samples_per_volume: Number of patches to extract per volume per epoch
            Higher = more training steps per epoch but longer epoch time
            Typical: 4-32 depending on volume size and desired augmentation

        patch_size: Target patch size for sampling
            Should match transform pipeline patch_size
            Example: (256, 256) for 2D, (64, 64, 64) for 3D

        batch_size: Number of patches per training batch
            Typical: 8-32 depending on model and VRAM

        num_workers: Number of parallel workers for data loading
            0 = main process only (debug/testing)
            > 0 = parallel dataloaders (production)

        shuffle_subjects_train: Whether to shuffle train subjects between epochs
        shuffle_patches_train: Whether to shuffle patches within queue

        prefetch_factor: ``"auto"`` or an int >= 1 -- the train queue's subject
            loader prefetch depth, resolved at build time against the clamped
            worker count (``data.loader.prefetch_factor``, #2673)
    """

    # No defaults for the knobs the schema owns: a caller states them (config/schemas/data).
    queue_length: int
    samples_per_volume: int
    patch_size: tuple[int, ...]
    batch_size: int
    num_workers: int
    pin_memory: bool  # the caller gates it on CUDA availability
    persistent_workers: bool  # requires num_workers > 0

    prefetch_factor: int | str = PREFETCH_AUTO
    dataset_type: str = "kspace"

    #: A digital-twin plan serves the largest slice and zero-pads smaller ones, which the
    #: twin then runs at their native size; only depth is checked for those subjects.
    pads_smaller_slices: bool = False

    # Shuffling
    shuffle_subjects_train: bool = True
    shuffle_patches_train: bool = True

    # Collation
    collation: dict | None = None
    enable_slab_mode: bool = False

    # Read by spectramr.data.plane.sampler_factory.
    sampler_type: str = "uniform"
    # The run's seed plan: the train queue's subject passes and refills draw from its stream.
    seed_plan: SeedPlan = field(default_factory=lambda: SeedPlan(master=0))
    sampler_label_name: str | None = None
    sampler_label_probabilities: dict | None = None
    sampler_probability_map: str | None = None

    # Optimization
    multiprocessing_context: str = DEFAULT_MULTIPROCESSING_CONTEXT
    worker_timeout_s: float = DEFAULT_WORKER_TIMEOUT_S

    @property
    def worker_options(self) -> WorkerOptions:
        """The validated worker start method and stall timeout."""
        return resolve_worker_options(self.multiprocessing_context, self.worker_timeout_s)

    def __post_init__(self):
        """Validate configuration."""
        if self.queue_length <= 0:
            raise ValueError(f"queue_length must be positive, got {self.queue_length}")

        if self.samples_per_volume <= 0:
            raise ValueError(f"samples_per_volume must be positive, got {self.samples_per_volume}")

        validate_prefetch_factor(self.prefetch_factor)

        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")

        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")

        _ = self.worker_options  # raises on an unknown context or a negative timeout

        if not self.patch_size or any(p <= 0 for p in self.patch_size):
            raise ValueError(f"patch_size must contain positive values, got {self.patch_size}")

    @staticmethod
    def from_training_config(config, *, patch_size: Any = None) -> TorchIOQueueConfig:
        """Create from TrainingSettings config object.

        Extracts relevant queue/sampling parameters from config.

        Args:
            config: TrainingSettings (or dict-like with getattr support)

        Returns:
            TorchIOQueueConfig instance
        """
        dataset_type = config.dataset_type if hasattr(config, "dataset_type") else "kspace"

        # ``modes.train.sampler`` wins over the flat ``sampling`` fields when it is declared.
        modes = getattr(config, "modes", None)
        train_mode = getattr(modes, "train", None) if modes is not None else None

        if train_mode is not None:
            samples_per_volume = train_mode.sampler.samples_per_volume
            queue_length = train_mode.sampler.queue_length
        else:
            samples_per_volume = config.sampling.samples_per_volume
            queue_length = config.sampling.queue_length

        patch_size = resolved_loader_patch(config.sampling, patch_size)
        batch_size = config.loader.batch_size
        num_workers = config.loader.num_workers

        enable_slab_mode = (
            config.sampling.enable_slab_mode if config.sampling.enable_slab_mode else False
        )
        collation = config.collation if hasattr(config, "collation") else None
        pin_memory = config.loader.pin_memory  # CUDA-gated by the caller (the director)
        # ``prefetch_factor`` is the authoritative knob; the deprecated
        # ``max_prefetch`` is folded into it at schema-load (_fold_legacy_prefetch).
        prefetch_factor = config.loader.prefetch_factor
        persistent_workers = config.loader.persistent_workers

        shuffle = train_sampler_shuffle(config)

        if train_mode is not None:
            sampler_type = train_mode.sampler.type
            sampler_label_name = train_mode.sampler.label_name
            sampler_label_probabilities = train_mode.sampler.label_probabilities
            sampler_probability_map = train_mode.sampler.probability_map
        else:
            sampler_type = "uniform"
            sampler_label_name = None
            sampler_label_probabilities = None
            sampler_probability_map = None

        return TorchIOQueueConfig(
            dataset_type=dataset_type,
            queue_length=queue_length,
            samples_per_volume=samples_per_volume,
            patch_size=patch_size,
            batch_size=batch_size,
            num_workers=num_workers,
            enable_slab_mode=enable_slab_mode,
            collation=collation,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            multiprocessing_context=config.loader.multiprocessing_context,
            worker_timeout_s=config.loader.worker_timeout_s,
            sampler_type=sampler_type,
            sampler_label_name=sampler_label_name,
            sampler_label_probabilities=sampler_label_probabilities,
            sampler_probability_map=sampler_probability_map,
            shuffle_subjects_train=shuffle,
            shuffle_patches_train=shuffle,
        )
