"""The batch loop of a validation pass."""

import functools
import logging
import traceback
from contextlib import ExitStack, nullcontext

import torch

from spectramr.core import cpu_meter
from spectramr.core.metrics.sample_scores import per_sample_scores
from spectramr.data.batch_types import TargetlessSampleError
from spectramr.data.collation.unpad import split_padded_batches
from spectramr.data.plane.device_chain import chain_on_device
from spectramr.infrastructure.logging.progress import make_progress
from spectramr.infrastructure.training.validation_rows import batch_identifiers, expand_depth
from spectramr.infrastructure.training.whole_items import images_as_rows, reads_whole_scans
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims
from spectramr.pipelines.training.loop.device_feed import open_feed
from spectramr.pipelines.training.validation.aggregation import (
    _accumulate_finite_metrics,
    _validation_batch_sample_count,
)
from spectramr.pipelines.training.validation.real import REAL_VAL_SPLIT
from spectramr.pipelines.training.validation.setup import _cap_validation_loader
from spectramr.pipelines.training.validation.staging import (
    _batch_field,
    _flatten_validation_fields,
    _stage_validation_batch,
    _unpack_validation_pair,
    _with_input,
    keeps_validation_depth,
)
from spectramr.pipelines.training.validation.twin import _twin_feed
from spectramr.pipelines.training.validation.visual_capture import capture_visual_samples

logger = logging.getLogger(__name__)


def _scored_rows(batches, *, per_slice: bool, whole_scans: bool = False):
    """``batches`` cut into what is scored one at a time.

    Volumes of unequal extent arrive zero-padded to the largest; scoring them per sample keeps
    fabricated slices out of the pass (``collation.unpad``). ``per_slice`` also cuts a volume into
    its slices, so a metric row is a slice (``validation_rows.expand_depth``); ``whole_scans`` keeps
    the images of a scan in one batch, as rows (``whole_items.images_as_rows``).
    """
    batches = split_padded_batches(batches)
    if whole_scans:
        return images_as_rows(batches)
    return expand_depth(batches) if per_slice else batches


def run_validation_batches(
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
):
    # Imported here: the reporting package pulls the plotting stack, which a
    # training start should not pay for before validation runs.
    from spectramr.infrastructure.reporting.cases.metric_sink import feed_from_validation_loop

    _ema_swap_context = vp._ema_swap_context
    _max_val_batches = vp._max_val_batches
    batch_rows = vp.batch_rows
    _batch_axes = vp._batch_axes
    _held_out = vp._held_out
    _embeds = vp._embeds
    _mem_trace = vp._mem_trace
    capture_images = vp.capture_images
    _pre_visual_ids = vp._pre_visual_ids
    _gen_timesteps_cache = vp._gen_timesteps_cache

    with _ema_swap_context(), torch.no_grad(), ExitStack() as _cap_scope:
        _val_loader = pipeline.data_loaders.get(split)
        if _val_loader is None:
            raise ValueError(f"No {split!r} data loader to run a {split} pass on.")
        _source_loader = _val_loader
        # The batch cap counts LOADER batches, so it applies before the splits
        # below; `i` then counts what was scored without shortening the pass.
        if _max_val_batches is not None:
            _val_loader = _cap_validation_loader(_val_loader, _max_val_batches, _cap_scope)
        # A 3-D model or a strategy that keeps depth takes whole volumes: its rows are per volume.
        per_slice = (
            batch_rows is not None
            and resolve_model_spatial_dims(pipeline.config.model) != 3
            and not keeps_validation_depth(strategy)
        )
        whole_scans = reads_whole_scans(pipeline.config)
        _cuts_depth = per_slice or whole_scans
        cut = functools.partial(_scored_rows, per_slice=per_slice, whole_scans=whole_scans)
        # A device transform chain sees whole loader batches, so its rows are cut after the feed.
        _rows_after_feed = chain_on_device(_source_loader)
        if not _rows_after_feed:
            _val_loader = cut(_val_loader)
        if batch_rows is not None:
            # A batch of several slices is scored per slice too, one row each.
            _cap_scope.enter_context(per_sample_scores())
        # Closed with the pass, so a capped or failed pass leaves no copy running ahead.
        _sized = hasattr(_val_loader, "__len__") and not _rows_after_feed
        _total = len(_val_loader) if _sized else None
        _val_feed = open_feed(
            _val_loader,
            pipeline.device,
            vp._device_prefetch,
            knob="validation.loader.device_prefetch",
            owner=pipeline,
            volumes_ahead=False,
        )
        _cap_scope.callback(_val_feed.close)
        _val_loader = cut(_val_feed) if _rows_after_feed else _val_feed
        i = -1  # counted by hand: enumerate would hold the last row until it has the next
        for val_batch in make_progress(
            cpu_meter.waited(_val_loader, "loader"),
            pipeline.config.logging,
            desc="Validating",
            total=_total,
            leave=False,
        ):
            i += 1
            if split == REAL_VAL_SPLIT:  # not served by the mixed loader that marks real batches
                val_batch = pipeline.data_loaders["train"].mark_real(val_batch)
            _layout_check = getattr(pipeline, "batch_layout_check", None)
            if i == 0 and _layout_check is not None:
                _layout_check.observe(
                    split,
                    val_batch,
                    wrappers=("split_padded_batches",)
                    + (("expand_depth",) if _cuts_depth else ()),
                )
            try:
                val_batch = _stage_validation_batch(val_batch, strategy, _batch_axes)
                # The validation twin corrupts the batch as loaded, before preprocessing.
                _staged = (
                    _with_input(val_batch, _batch_field(val_batch, "input"))
                    if _held_out is not None and _held_out.needs_feed()
                    else None
                )
                # Validation Preprocessing (ComplexGuard + 5D->4D + Square Padding).
                _flatten_validation_fields(val_batch, pipeline.config, strategy)
                _val_input, _val_target = _unpack_validation_pair(strategy, val_batch)

                _sink = getattr(strategy, "_per_case_metric_sink", None)
                _sink_mark = getattr(_sink, "n_observed", 0)
                # The first batch of each validation pass is a ``val`` snapshot step.
                _snapshots = getattr(strategy, "snapshot_session", None)
                _val_snap = (
                    _snapshots.step("val", iteration, val_batch)
                    if _snapshots is not None and i == 0
                    else nullcontext()
                )
                _step = functools.partial(_validation_call, val_batch, _val_input, _val_target, i)
                # The held-out levels replay the draws this call makes from this state.
                _id_rng = _held_out.rng_state() if _held_out is not None else None
                with _val_snap, _embeds.window() if _embeds is not None else nullcontext():
                    metrics = _step()

                if capture_images and visual_samples is None:
                    visual_samples = capture_visual_samples(
                        strategy,
                        pipeline,
                        val_batch,
                        _val_input,
                        _val_target,
                        _pre_visual_ids,
                        _gen_timesteps_cache,
                        visual_samples,
                    )
                if _held_out is not None:
                    _feed = (
                        _twin_feed(
                            strategy, _staged, _val_target, i, _validation_call, pipeline.config
                        )
                        if _staged is not None
                        else None
                    )
                    metrics = {**metrics, **_held_out.run(_step, metrics, _id_rng, _feed)}
                batch_n = _validation_batch_sample_count(val_batch, _val_input, _val_target)
                if batch_n is None or batch_n <= 0:
                    # Reported, never inferred: this batch is weighted as one
                    # sample and the count is surfaced after the loop. Silently
                    # mixing weight-1 and weight-N batches would re-create the
                    # defect this weighting exists to remove.
                    batch_n = 1
                    val_unweighted_batches += 1
                _accumulate_finite_metrics(val_accum, val_finite, val_seen, metrics, batch_n)
                feed_from_validation_loop(
                    _sink, metrics, step=iteration, batch_index=i, observed_before=_sink_mark
                )
                val_count += 1
                val_samples += batch_n
                _mem_trace.after_batch(i)
                if batch_rows is not None:
                    batch_rows.add(i, batch_n, batch_identifiers(val_batch, batch_n), metrics)
                if _embeds is not None:
                    _embeds.add(val_batch, batch_n)
            except TargetlessSampleError:
                raise
            except Exception as e:
                # A systematic failure (shape mismatch, OOM) raises on
                # every val batch, so only the first failure in a
                # ``_run_validation`` call logs the full traceback.
                exc_type = type(e).__name__
                if _val_warn_count == 0:
                    _first_val_failure = traceback.format_exc()
                    logger.warning(
                        "[Warning] Val batch %d failed (%s): %s\n%s",
                        i,
                        exc_type,
                        e,
                        _first_val_failure,
                    )
                else:
                    logger.warning(
                        "[Warning] Val batch %d failed (%s): %s "
                        "(traceback suppressed; first failure has it)",
                        i,
                        exc_type,
                        e,
                    )
                _val_warn_count += 1
                continue
            finally:
                # Each row is a view of its volume, which must go before the next one is copied.
                val_batch = _staged = _val_input = _val_target = _step = None
    return (
        val_count,
        val_samples,
        val_unweighted_batches,
        _val_warn_count,
        _first_val_failure,
        visual_samples,
    )
