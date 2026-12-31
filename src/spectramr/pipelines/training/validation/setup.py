"""Validation loader capping."""

import inspect
import itertools
import logging
import math
from contextlib import ExitStack

from spectramr.core.device_backend import current_accelerator_backend
from spectramr.data.plane.device_chain import served_batches
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.distributed.state_io import state_io_of
from spectramr.infrastructure.training.bottleneck_embeddings import embeddings_for
from spectramr.infrastructure.training.held_out_pass import HeldOutPass
from spectramr.infrastructure.training.validation_memory import ValidationMemoryTrace
from spectramr.infrastructure.training.validation_rows import (
    ValidationBatchRows,
    validation_batches_csv_for,
)
from spectramr.pipelines.training.loop.device_feed import resolve_feed_depth
from spectramr.pipelines.training.validation.context import ValidationPass
from spectramr.pipelines.training.validation.staging import validation_step_takes_batch_data

logger = logging.getLogger(__name__)


def _cap_validation_loader(loader, max_batches: int, scope: ExitStack):
    """The first ``max_batches`` single-rank batches, split across ranks when the loader is sharded.

    A per-rank ``islice`` would score ``max_batches`` batches on every rank, so the covered
    subjects would grow with the world size. A sharded loader instead restricts its sampler
    to the first ``max_batches * batch_size`` items of the shared order for the life of ``scope``.
    """
    limited = getattr(getattr(loader, "sampler", None), "limited", None)
    if limited is not None:  # ShardedEvalSampler, or a plane loader's ShardedOrder
        scope.enter_context(limited(max_batches * loader.batch_size))
        return loader
    return itertools.islice(served_batches(loader), max_batches)


def prepare_validation(
    pipeline,
    strategy,
    iteration,
    epoch,
    logging_service,
    output_paths,
    metrics_service,
    tb_writer,
    csv_file,
    split,
) -> ValidationPass:
    if logging_service:
        logging_service.log_info(
            f"[VAL] Starting validation at epoch {epoch}, iteration {iteration}..."
        )

    # ✅ SSOT: Extract logging config from strategy (passed from bootstrap)
    logging_config = None
    if hasattr(strategy, "config") and hasattr(strategy.config, "logging"):
        logging_config = strategy.config.logging

    # ✅ SSOT: Determine if we should capture validation images
    # (only if strategy doesn't already log them internally)
    should_log_images = False
    validation_image_interval = 1  # Default from schema
    max_images_per_batch = 4  # Default from schema
    log_input_images = False  # Default from schema
    log_difference_images = True  # Default from schema
    save_validation_images = True  # Default from schema

    if logging_config is not None:
        should_log_images = bool(
            logging_config.images.log_validation or logging_config.images.save_validation
        )
        # Extract interval with config override
        validation_image_interval = max(1, logging_config.intervals.validation_images)
        # Extract max images from schema
        max_images_per_batch = logging_config.images.max_per_batch
        # Extract boolean flags from schema
        log_input_images = logging_config.images.log_input
        log_difference_images = logging_config.images.log_difference
        save_validation_images = logging_config.images.save_validation

    capture_images = (
        should_log_images
        and (tb_writer is not None or metrics_service is not None)
        and (iteration % validation_image_interval == 0)
        and not getattr(strategy, "logs_validation_images_in_step", False)
    )

    # Identity snapshot, not a clear: a strategy that sets these only in training (trajectory)
    # must keep feeding the downstream override exactly as before.
    _pre_visual_ids = (
        id(getattr(strategy, "_last_visual_pred", None)),
        id(getattr(strategy, "_last_visual_target", None)),
    )

    logger.info(f"\n[Pipeline] Validating at iter {iteration}...")

    # Reset stateful metrics (e.g., FID) before validation
    if hasattr(strategy, "reset_validation_metrics"):
        strategy.reset_validation_metrics()

    # Free training memory before validation to prevent OOM: empty_cache returns
    # the allocator's cached blocks. validation.empty_cache_before_validation lets
    # memory-headroom runs skip the allocator re-grow on the next train step.
    _val_cfg = getattr(getattr(strategy, "config", None), "validation", None)
    _empty_cache_before_val = (
        getattr(_val_cfg, "empty_cache_before_validation", True) if _val_cfg is not None else True
    )
    # Opt-in per-batch rows (validation.per_batch_rows): collected on the device
    # through the loop and written once after it, beside the validation CSV.
    # Every rank writes its own file (a sharded validation sees 1/N of the set
    # per rank); no csv_file means no training CSV to sit beside.
    batch_rows: ValidationBatchRows | None = None
    # The held-out test pass always writes them: its report is per slice.
    if csv_file is not None and (
        split == "test" or bool(getattr(_val_cfg, "per_batch_rows", False))
    ):
        _rank = RankUtility.get_rank()
        _rows_path = validation_batches_csv_for(csv_file)
        if _rank:
            _rows_path = _rows_path.with_name(f"validation_batches_rank{_rank}.csv")
        batch_rows = ValidationBatchRows(_rows_path, iteration=iteration, epoch=epoch)
    _accel_backend = current_accelerator_backend()
    if _empty_cache_before_val and _accel_backend is not None:
        _accel_backend.empty_cache()

    # One memory line per pass at start, every N batches and end, on rank 0 only (the
    # end line also carries the peak over ranks). Diagnoses validation OOM.
    def _emit_val_mem(message: str) -> None:
        if logging_service:
            logging_service.log_info(message)
        else:
            logger.info(message)

    _mem_trace = ValidationMemoryTrace(
        getattr(pipeline, "device", None),
        emit=_emit_val_mem if RankUtility.is_main_rank() else (lambda _message: None),
    )
    _mem_trace.start()

    ema_active = getattr(pipeline, "ema", None) is not None
    import contextlib

    @contextlib.contextmanager
    def _ema_swap_context():
        """Delegate to the swap SSOT, or do nothing when this arm has no EMA."""
        if not ema_active:
            yield
            return
        # The swap goes through the strategy's state_io: under FSDP the live
        # generator holds shards, so the shadow is loaded the way a checkpoint is.
        with state_io_of(getattr(pipeline, "parallel", None)).swap_in(
            pipeline.generator, pipeline.ema.module
        ):
            yield

    # Per-call validation cap: validation.loader.num_batches, else num_samples
    # converted to a batch budget.
    # C8: the same axis identity the train loop resolves, from the same
    # resolver. Resolved once here, not per batch -- ``resolve_axes_for`` walks
    # the config. Train and val MUST agree: a batch whose axes differ between
    # the two would let a metric grade a frame axis it was never told about.
    from spectramr.data.axis_exposure import resolve_axes_for

    _batch_axes = resolve_axes_for(getattr(pipeline.config, "data", None))

    val_cfg = getattr(pipeline.config, "validation", None)
    _max_val_batches: int | None = None
    if val_cfg is not None and split.startswith("val"):
        _max_val_batches = val_cfg.loader.num_batches if val_cfg else None
        if _max_val_batches is None:
            # ``num_samples`` (legacy) → convert to a batch budget.
            _ns = val_cfg.loader.num_samples if val_cfg else None
            if _ns is not None:
                _bs = (val_cfg.loader.batch_size if val_cfg else None) or 1
                _max_val_batches = max(1, math.ceil(_ns / max(1, _bs)))

    _device_prefetch = resolve_feed_depth(
        val_cfg.loader if val_cfg is not None else None,
        pipeline.device,
        "validation.loader.device_prefetch",
    )

    # Resolve the strategy's validation_step signature ONCE before the batch
    # loop: it is run-invariant, so introspecting it per batch (N_batches times
    # N_validations) is wasted reflection.
    _vs_params = list(inspect.signature(strategy.validation_step).parameters.keys())
    # The batch reaches a base step that names `batch_data` through an override's **kwargs.
    if "batch_data" not in _vs_params and validation_step_takes_batch_data(type(strategy)):
        _vs_params.append("batch_data")
    # Memo for the fallback generator.forward signature check: the
    # generator is bound inside the loop, so we cache the run-invariant
    # "has timesteps param" result by id() rather than re-introspecting per batch.
    _gen_timesteps_cache: dict[int, bool] = {}
    # One held-out SEVERITY runner per pass; the test split is scored in distribution only.
    _held_out = HeldOutPass.for_strategy(strategy, pipeline.device) if split == "val" else None
    # Opt-in bottleneck embeddings, hooked only around the in-distribution validation_step.
    _embed_run = embeddings_for(strategy, pipeline, (output_paths or {}).get("run_output_dir"))
    _embeds = _embed_run.begin_pass(split, iteration, strategy) if _embed_run is not None else None
    return ValidationPass(
        _pre_visual_ids=_pre_visual_ids,
        capture_images=capture_images,
        log_difference_images=log_difference_images,
        log_input_images=log_input_images,
        logging_config=logging_config,
        max_images_per_batch=max_images_per_batch,
        save_validation_images=save_validation_images,
        batch_rows=batch_rows,
        _mem_trace=_mem_trace,
        _ema_swap_context=_ema_swap_context,
        _batch_axes=_batch_axes,
        _max_val_batches=_max_val_batches,
        _device_prefetch=_device_prefetch,
        _gen_timesteps_cache=_gen_timesteps_cache,
        _held_out=_held_out,
        _embeds=_embeds,
        _vs_params=_vs_params,
    )
