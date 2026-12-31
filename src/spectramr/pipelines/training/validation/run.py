"""One validation pass over `data_loaders[split]`, as an ordered run of stages."""

import torch

from spectramr.infrastructure.distributed.running_statistics import share_running_statistics
from spectramr.pipelines.training.validation.capture_state import escalate_capture_misses
from spectramr.pipelines.training.validation.collectives import reduce_validation_pass
from spectramr.pipelines.training.validation.condition_scores import (
    begin_condition_scores,
    publish_condition_scores,
)
from spectramr.pipelines.training.validation.group_worst import inject_worst_group_loss
from spectramr.pipelines.training.validation.images import log_validation_images
from spectramr.pipelines.training.validation.loop import run_validation_batches
from spectramr.pipelines.training.validation.real import REAL_VAL_SPLIT, run_real_validation
from spectramr.pipelines.training.validation.rng_fork import validation_rng_fork
from spectramr.pipelines.training.validation.setup import prepare_validation
from spectramr.pipelines.training.validation.step_call import make_validation_call
from spectramr.pipelines.training.validation.summary import summarise_validation


def _run_validation(pipeline, *args, **kwargs):
    """Run one validation pass (``_run_validation_pass``) without consuming the training RNG stream."""
    with validation_rng_fork(getattr(pipeline, "device", None)):
        # First, so the run's own pass leaves the last state in the strategy and the controller.
        run_real_validation(_run_validation_pass, pipeline, *args, **kwargs)
        return _run_validation_pass(pipeline, *args, **kwargs)


def _run_validation_pass(
    pipeline,
    strategy,
    iteration,
    epoch,
    logging_service,
    output_paths=None,
    metrics_service=None,
    tb_writer=None,  # TensorBoard writer for validation metrics
    csv_file=None,
    split: str = "val",
):
    """Run validation loop over ``data_loaders[split]`` (``"test"``: the held-out pass, never capped)."""
    val_accum = {}
    # Per key: the samples behind its sum (finite only) and the samples that
    # emitted it at all; their difference is the skip count (#2545).
    val_finite = {}
    val_seen = {}
    val_count = 0
    # Epoch metrics are a SAMPLE-weighted mean, not a batch-weighted one
    # (issue #1347). ``val_count`` stays a batch count because the
    # "every batch raised" guard below is about batches; ``val_samples`` is the
    # divisor: a batch-weighted mean with ``drop_last=False`` lets a short final
    # batch weigh as much as a full one (0.8 dB on a 24-image set split 4x5 + 1x4).
    val_samples = 0
    val_unweighted_batches = 0

    visual_samples: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    avg_metrics = {}
    # Visible to every iteration of the val loop so the per-batch except
    # block can collapse repeated tracebacks.
    _val_warn_count = 0
    _first_val_failure = ""  # full traceback of the first val-batch failure

    vp = prepare_validation(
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
    )
    _validation_call = make_validation_call(vp, strategy)
    begin_condition_scores(strategy)
    share_running_statistics(
        getattr(pipeline, "generator", None), getattr(pipeline.config, "parallel", None)
    )
    (
        val_count,
        val_samples,
        val_unweighted_batches,
        _val_warn_count,
        _first_val_failure,
        visual_samples,
    ) = run_validation_batches(
        vp,
        _validation_call,
        pipeline,
        strategy,
        iteration,
        split,
        val_accum,
        val_finite,
        val_seen,
        val_count,
        val_samples,
        val_unweighted_batches,
        _val_warn_count,
        _first_val_failure,
        visual_samples,
    )
    inject_worst_group_loss(strategy, val_accum, val_finite, val_seen, val_samples)
    val_accum, val_finite, val_seen, val_samples, batch_counts = reduce_validation_pass(
        vp,
        pipeline,
        logging_service,
        tb_writer,
        val_accum,
        val_finite,
        val_seen,
        val_count,
        val_samples,
        val_unweighted_batches,
        _val_warn_count,
        _first_val_failure,
    )

    if val_samples > 0:
        publish_condition_scores(
            strategy, pipeline, split, val_accum, val_finite, val_seen, val_samples
        )
        avg_metrics = summarise_validation(
            pipeline,
            strategy,
            iteration,
            epoch,
            logging_service,
            tb_writer,
            csv_file,
            val_accum,
            val_finite,
            val_seen,
            val_count,
            val_samples,
            batch_counts,
            label=REAL_VAL_SPLIT if split == REAL_VAL_SPLIT else "Validation",
        )
        escalate_capture_misses(strategy, logging_service, vp.capture_images, visual_samples)
        log_validation_images(
            vp,
            strategy,
            iteration,
            epoch,
            logging_service,
            metrics_service,
            tb_writer,
            visual_samples,
        )
    return avg_metrics
