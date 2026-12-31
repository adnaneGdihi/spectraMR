"""Training Environment Director

Orchestrates all builders to create a complete training environment.
This is the high-level entry point for building training components.
"""

import logging
from collections.abc import Mapping
from typing import Any

import torch

from spectramr.data.staging import barrier_after_staging, open_staging_group
from spectramr.infrastructure.builders.context import (
    BuilderContext,
    accepts_builder_context,
)
from spectramr.infrastructure.distributed.strategy_registry import (
    ParallelRuntime,
)

from .compile_apply import CompileRecord, apply_compile, compile_is_enabled
from .data_builder import DataBuilder
from .director_parallel import ParallelResolutionMixin
from .environment import TrainingEnvironment
from .loss_builder import LossBuilder
from .memory_format import apply_channels_last
from .model_builder import ModelBuilder
from .optimization_builder import OptimizationBuilder

logger = logging.getLogger(__name__)


class TrainingEnvironmentDirector(ParallelResolutionMixin):
    """High-level orchestrator that builds complete training environment.

    Coordinates all specialized builders in the correct order to create
    an immutable TrainingEnvironment with all components ready for training.

    Attributes:
        _config: Training configuration
        _device: Resolved device for training

    Example:
        >>> director = TrainingEnvironmentDirector(config)
        >>> env = director.build_environment()
        >>> # Use environment in strategy
        >>> strategy = GANTrainingStrategy(env=env)
    """

    @accepts_builder_context
    def __init__(self, ctx: BuilderContext) -> None:
        """Initialize TrainingEnvironmentDirector.

        Args:
            config: Immutable training configuration
        """
        config = ctx.config
        self._config = config
        self._device = self._resolve_device()
        logger.info(f"TrainingEnvironmentDirector initialized on {self._device}")

    def build_environment(
        self,
        *,
        with_test_loader: bool = True,
        checkpoint_layout: Mapping[str, Any] | None = None,
    ) -> TrainingEnvironment:
        """Build complete training environment in correct order.

        Orchestrates all builders to create models, optimizers, losses,
        data loaders, and metrics. ``with_test_loader=False``
        leaves the held-out test set unindexed (``data.source.test_pass: infer``).
        ``checkpoint_layout`` is the generator layout of the checkpoint a resume will
        load (``checkpointing.legacy_layout``); the models must be built with it before
        the optimizer exists.

        Returns:
            TrainingEnvironment: Immutable container with all components

        Raises:
            ValueError: If any builder fails validation
        """
        logger.info("Building training environment...")

        self._enforce_parallel_compat()

        # Resolved FIRST so a refused combination fails here rather than after
        # the models, optimizers and dataloaders have been built on a cluster
        # node. The placement is a fact about the strategy, not a knob -- see
        # compile_placement for the measurements behind each row.
        placement = self._resolve_compile_placement()
        wants_compile = compile_is_enabled(self._config)
        if wants_compile and placement.refused:
            raise RuntimeError(placement.refusal)
        if wants_compile and placement.advisory:
            logger.warning(placement.advisory)
        compile_record = CompileRecord()

        # 1. Models (must come first - needed by optimizers)
        logger.info("Step 1/4: Building models...")
        model_builder = (
            ModelBuilder(
                self._config,
                self._device,
                warm_start=True,
                checkpoint_layout=checkpoint_layout,
            )
            .build_generator()
            .build_discriminator()
            .build_encoder_decoder()
            .validate()
            # No .compile() here. Compilation is placed per strategy now
            # (compile_placement); at this point the wraps have not happened,
            # which is the wrong point for every strategy but DeepSpeed.
            # It also means build_ema deep-copies the BARE model, so the
            # shadow tracks weights rather than an OptimizedModule.
            .build_ema()
        )
        models = model_builder.build()
        ema_model = model_builder.ema
        logger.info(f"Models created: {list(models.keys())}")

        memory_format_record = apply_channels_last(models, self._config)

        # 1b. Parallelism, Stage A — BEFORE optimizers exist.
        #
        # FSDP must wrap here: FSDP.__init__ flattens parameters into a shard and
        # re-points their storage, so an optimizer built first would receive
        # shard-shaped gradients against full-shape moment buffers (a shape error
        # on the first step, or a silently wrong update under `foreach`) and
        # would allocate full-size state, defeating the point of sharding.
        # SyncBatchNorm also belongs here, since it rebuilds BatchNorm modules.
        parallel_plugin, parallel_ctx = self._resolve_parallel()
        if parallel_plugin is not None:
            models = parallel_plugin.prepare_models(models, parallel_ctx)
            parallel_plugin.prepare_ema(ema_model, models, parallel_ctx)

        # FSDP compiles here -- torch.compile(FSDP(m)), the recommended order --
        # and DeepSpeed compiles here because initialize() must receive an
        # already-compiled module (Stage A is a no-op for it).
        if placement.stage == "after_stage_a":
            models, compile_record = apply_compile(
                models, self._config, stage="after_stage_a", device=self._device
            )

        # 2. Optimization (depends on models)
        logger.info("Step 2/4: Building optimization components...")
        optimizers, schedulers, scaler = (
            OptimizationBuilder(self._config, models=models)
            .build_optimizers()
            .build_schedulers()
            .build_grad_scaler()
            .validate()
            .build()
        )
        logger.info(f"Optimizers created: {list(optimizers.keys())}")

        # 2b. Parallelism, Stage B — AFTER optimizers exist.
        #
        # DP/DDP wrap here on purpose: neither changes parameter identity, so the
        # optimizers stay valid, and wrapping earlier would make every downstream
        # consumer that expects a bare module (count_parameters, the optimizer
        # builder's model selection) see a DistributedDataParallel instead.
        parallel_runtime = None
        if parallel_plugin is not None:
            result = parallel_plugin.adopt(models, optimizers, schedulers, parallel_ctx)
            models, optimizers, schedulers = (
                result.models,
                result.optimizers,
                result.schedulers,
            )
            mesh = parallel_ctx.mesh
            provenance = dict(result.provenance)
            if mesh is not None:
                provenance["mesh"] = mesh.provenance()
            parallel_runtime = ParallelRuntime(
                strategy=parallel_plugin.name,
                step_policy=result.step_policy,
                checkpoint_adapter=parallel_plugin.checkpoint_adapter(parallel_ctx),
                provenance=provenance,
                mesh=mesh,
            )

        # Compile last for the strategies that wrap late. For ddp this is what
        # lets dynamo see the wrapper and engage DDPOptimizer, which splits the
        # graph at allreduce bucket boundaries; for the single-device path it
        # additionally keeps the optimizer, built above, looking at a bare
        # module (#2174).
        if placement.stage == "after_stage_b":
            models, compile_record = apply_compile(
                models, self._config, stage="after_stage_b", device=self._device
            )

        # 3. Losses (independent)
        logger.info("Step 3/4: Building loss functions...")
        losses = (
            LossBuilder(self._config, self._device)
            .build_reconstruction_losses()
            .build_adversarial_losses()
            .build_physics_losses()
            .build_regularization_losses()
            .validate()
            .build()
        )
        logger.info(f"Losses created: {list(losses.keys())}")

        # 4. Data loaders (independent)
        logger.info("Step 4/4: Building data loaders...")
        staging_cfg = self._config.data.staging
        staging_group = (
            open_staging_group(staging_cfg) if staging_cfg.mode == "node_local" else None
        )
        data_builder = DataBuilder(self._config, self._device)
        if self._config.data.sampling.patch_size == "auto":
            from spectramr.infrastructure.training.builders.patch_auto import auto_patch_resolver

            data_builder.with_patch_resolver(
                auto_patch_resolver(
                    models["generator"],
                    self._config,
                    self._device,
                    optimizer=optimizers.get("opt_g"),
                )
            )
        data_builder.build_train_val_loaders()
        if with_test_loader:
            data_builder.build_test_loader()
        data_loaders = data_builder.validate().build()
        if staging_cfg.mode == "node_local":
            barrier_after_staging(staging_cfg, staging_group)
        logger.info(f"Data loaders created: {list(data_loaders.keys())}")

        # Sampler substitution (DistributedSampler) belongs to the strategy:
        # only the process-group-backed ones need it, and only they know it.
        if parallel_plugin is not None:
            data_loaders = parallel_plugin.prepare_data_loaders(data_loaders, parallel_ctx)

        # Return immutable environment
        env = TrainingEnvironment(
            models=models,
            optimizers=optimizers,
            schedulers=schedulers,
            losses=losses,
            data_loaders=data_loaders,
            parallel=parallel_runtime,
            compile=compile_record,
            memory_format=memory_format_record,
            initialization=model_builder.initialization,
            data_split=data_builder.split_provenance or None,
            data_groups=data_builder.group_vocabulary,
            data_workers=data_builder.worker_decisions or None,
            sampler_overrides=data_builder.sampler_overrides or None,
            patch_plan=data_builder.patch_plan,
            batch_layout_check=data_builder.batch_layout_check,
            metrics={},
            scaler=scaler,
            device=self._device,
            config=self._config,
            ema=ema_model,
            generator_weights=model_builder.generator_weights,
        )

        logger.info("Training environment built successfully!")
        return env

    def _resolve_device(self) -> torch.device:
        """The device ``bootstrap.build_container`` resolved; raises when it was not built.

        Re-resolving from ``run.device`` here would drop a CLI ``--device`` (SSOT audit E4).
        """
        from spectramr.domain.interfaces.service_interfaces import IDeviceManager
        from spectramr.infrastructure.di import resolve_service

        device = resolve_service(IDeviceManager).get_device()
        logger.info(f"Device resolved from DI container: {device}")
        return device
