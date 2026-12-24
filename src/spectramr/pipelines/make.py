"""Model/Dataset Creation Pipeline - Config-Driven Factory Interface.

This pipeline provides a unified interface for creating models, optimizers,
and datasets directly from TrainingSettings configuration.

Single Source of Truth: TrainingSettings (loaded from YAML via ``from_yaml``,
or supplied in-memory by a scripting-API caller via the ``config=`` argument).
"""

import logging
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.enums import SplitRole
from spectramr.config.settings import TrainingSettings
from spectramr.core.compute_device import resolve_torch_device
from spectramr.infrastructure.builders.leaf.optimizer_builders import OptimizerBuilder
from spectramr.infrastructure.checkpointing.restore import weights
from spectramr.pipelines.make_resolve import (
    _config_path_label,
    _loader_shuffles,
    _refuse_substitution_for_a_declared_test_set,
    _resolve_settings,
    _resolve_split,
)

logger = logging.getLogger(__name__)


def _install_run_plan(config: TrainingSettings) -> None:
    """Install the run's SeedPlan when no run has: the plane's draws are rooted in it, and a
    scripting-API process has no ``seed_and_check_health``. A plan a run installed is kept."""
    from spectramr.core.seeding import SeedPlan, active_plan, install_plan

    if active_plan() is None:
        install_plan(SeedPlan.from_settings(config))


def make_model(
    config_path: Path | None = None,
    device: str | None = None,
    checkpoint_path: Path | None = None,
    *,
    config: TrainingSettings | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Create a model from configuration.

    Args:
        config_path: Path to training config YAML (or omit and pass ``config``).
        device: Device to create model on ('cuda' or 'cpu'); ``None`` resolves via the accelerated-run contract.
        checkpoint_path: Optional checkpoint to load weights from.
        config: An in-memory ``TrainingSettings`` (scripting-API path); takes
            precedence over ``config_path``.

    Returns:
        Tuple of (model, metadata).
    """
    device = resolve_torch_device(
        None if device is None else str(device), pipeline="train", source="make_model(device=)"
    ).device
    device_obj = torch.device(device)
    config = _resolve_settings(config_path, config)
    logger.info(f"Config loaded: model={config.model.model_type}")

    # Create model through the canonical builder -- the same one training uses.
    # This module advertises "Single Source of Truth: TrainingSettings", but the
    # `ModelFactory.create_model(config.model)` it called was handed a bare
    # ModelConfigSchema and so ran the branch that drops `acceleration_config`
    # and `kspace_log_scaled`, quietly building a different model than the same
    # config trains. ModelBuilder's injections are contract-gated, so nothing
    # reaches a constructor that does not declare it.
    logger.info(f"Creating model: {config.model.model_type}")
    from spectramr.infrastructure.training.builders.model_builder import ModelBuilder

    # Without a checkpoint of its own, the model is warm-started as training would be
    # (stage-1 VAE, model.checkpoint_path): scripted callers hand it straight to fit.
    model = (
        ModelBuilder(config, device_obj, warm_start=not checkpoint_path)
        .build_generator()
        .validate()
        .build()["generator"]
    )
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model created: {num_params} parameters")

    if checkpoint_path:
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        weights(checkpoint_path, "generator", model, policy="exact")
        logger.info("Weights loaded successfully")

    metadata = {
        "config_path": _config_path_label(config_path),
        "model_type": config.model.model_type,
        "device": device,
        "num_parameters": num_params,
        "checkpoint_loaded": checkpoint_path is not None,
    }

    return model, metadata


def make_optimizer(
    config_path: Path | None = None,
    model: torch.nn.Module | None = None,
    *,
    config: TrainingSettings | None = None,
) -> tuple[torch.optim.Optimizer, dict[str, Any]]:
    """Create an optimizer from configuration.

    Args:
        config_path: Path to training config YAML (or omit and pass ``config``).
        model: Model to optimize (required).
        config: An in-memory ``TrainingSettings`` (scripting-API path); takes
            precedence over ``config_path``.

    Returns:
        Tuple of (optimizer, metadata).
    """
    if model is None:
        raise ValueError("make_optimizer: 'model' is required")
    config = _resolve_settings(config_path, config)
    logger.info(f"Config loaded: optimizer={config.optimization.optimizer.type}")

    # Create optimizer
    logger.info(f"Creating optimizer: {config.optimization.optimizer.type}")
    builder = OptimizerBuilder(config, params=model.parameters())
    optimizer = builder.validate().build()
    logger.info(f"Optimizer created with lr={config.optimization.optimizer.learning_rate}")

    metadata = {
        "config_path": _config_path_label(config_path),
        "optimizer_type": config.optimization.optimizer.type,
        "learning_rate": config.optimization.optimizer.learning_rate,
    }

    return optimizer, metadata


def make_dataset(
    config_path: Path | None = None,
    split: str = "train",
    *,
    config: TrainingSettings | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Create a dataset from configuration.

    Args:
        config_path: Path to training config YAML (or omit and pass ``config``).
        split: Dataset split — ``"train"``, ``"val"``/``"validation"``, or
            ``"test"``. Anything else raises (see :func:`_resolve_split`).
        config: An in-memory ``TrainingSettings`` (scripting-API path); takes
            precedence over ``config_path``.

    Returns:
        Tuple of (dataset, metadata).
    """
    config = _resolve_settings(config_path, config)
    _refuse_substitution_for_a_declared_test_set(config, split)
    loader_key = _resolve_split(split)
    _install_run_plan(config)
    logger.info(f"Config loaded: dataset={config.data.dataset_type}, split={split}")

    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    director = DataPipelineDirector(config)
    train_loader, val_loader = director.build_dataloaders(
        num_workers=0,
        split_role=SplitRole.TRAINING,
        val_only=loader_key != "train",
    )

    loader = train_loader if loader_key == "train" else val_loader
    if loader is None:
        raise RuntimeError(
            f"Director produced no {loader_key!r} loader for split={split!r}. "
            "Refusing to substitute another split's data."
        )
    dataset = loader.dataset

    logger.info(f"Dataset created: {len(dataset)} samples")  # type: ignore[arg-type]

    metadata = {
        "config_path": _config_path_label(config_path),
        "dataset_type": config.data.dataset_type,
        "split": split,
        # What was ASKED for vs what was actually read. They differ for 'test',
        # which has no held-out loader yet (#665) — a divergence the artifact must
        # state rather than hide (cf. the debug-snapshot provenance contract).
        "split_resolved": loader_key,
        "num_samples": len(dataset),  # type: ignore[arg-type]
        "batch_size": config.data.loader.batch_size,
    }

    return dataset, metadata


def make_dataloader(
    config_path: Path | None = None,
    split: str = "train",
    num_workers: int | None = None,
    *,
    config: TrainingSettings | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Create a dataloader from configuration.

    Delegates to :class:`~spectramr.infrastructure.builders.directors.data_pipeline_director.DataPipelineDirector`
    instead of instantiating ``torch.utils.data.DataLoader`` here. This
    keeps the pipelines layer free of direct ``DataLoader`` construction
    (CLAUDE.md pitfall #11 — data SSOT lives in
    :mod:`spectramr.data` + the director). Phase 4 of
    ``TODO/backlog_ssot_and_layering_cleanup.md``.

    Args:
        config_path: Path to training config YAML (or omit and pass ``config``).
        split: Dataset split — ``"train"``, ``"val"``/``"validation"``, or
            ``"test"``. Anything else raises (see :func:`_resolve_split`).
        num_workers: Override number of workers (passed to the director).
        config: An in-memory ``TrainingSettings`` (scripting-API path); takes
            precedence over ``config_path``.

    Returns:
        Tuple of (dataloader, metadata).

    .. note::

       There is deliberately **no** ``batch_size`` parameter. It used to exist,
       documented as "currently unused ... kept for backward-compat", and a
       caller passing ``batch_size=999`` silently got the config's value. Batch
       size is not this builder's to own, and an override here would not be a
       harmless convenience:

       * ``config.data.loader.batch_size`` is the SSOT, and the director exposes
         only a **val-side** override (``val_batch_size``) — there is no
         train-side target to bind to at all;
       * ``strided_validation_subset`` derives the validation **stride** from the
         val batch size, so changing it changes *which records* the val set
         contains, not merely how they are grouped;
       * ``dataset_type='cine'`` raises unless ``loader.batch_size == 1``, a guard
         an override would route around.

       Set ``data.loader.batch_size`` in the config instead.
    """
    config = _resolve_settings(config_path, config)
    _refuse_substitution_for_a_declared_test_set(config, split)
    loader_key = _resolve_split(split)
    _install_run_plan(config)

    # Build via the canonical data-pipeline director (SSOT entry point).
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    director = DataPipelineDirector(config)
    if num_workers is None:
        num_workers = config.data.loader.num_workers
    train_loader, val_loader = director.build_dataloaders(
        num_workers=num_workers,
        persistent_workers=False,
        split_role=SplitRole.TRAINING,
        val_only=loader_key != "train",
    )

    dataloader = train_loader if loader_key == "train" else val_loader
    if dataloader is None:
        raise RuntimeError(
            f"Director produced no {loader_key!r} loader for split={split!r}. "
            "Refusing to substitute another split's data."
        )

    logger.info(
        f"DataLoader resolved: {len(dataloader)} batches (num_workers={num_workers}, split={split})"
    )

    metadata = {
        "config_path": _config_path_label(config_path),
        "dataset_type": config.data.dataset_type,
        "split": split,
        "split_resolved": loader_key,
        "num_batches": len(dataloader),
        "batch_size": getattr(dataloader, "batch_size", config.data.loader.batch_size),
        "num_workers": num_workers,
        # Read off the CONSTRUCTED loader, not inferred from the split name.
        # ``split == "train"`` was a guess that happened to be right for the
        # default path and wrong for any arm that turns train shuffling off.
        "shuffle": _loader_shuffles(dataloader),
    }

    return dataloader, metadata
