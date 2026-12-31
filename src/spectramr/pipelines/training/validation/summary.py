"""The validation CSV row writer."""

import csv
import logging
import math
from pathlib import Path
from typing import Any

from spectramr.core.seeding import seed_stamp
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.held_out_pass import describes_the_pass
from spectramr.infrastructure.training.null_space_alert import null_space_alert_row
from spectramr.infrastructure.training.validation_rows import validation_csv_for
from spectramr.pipelines.training.validation.aggregation import (
    _apply_monitor_coverage,
    _apply_monitor_pos_inf,
    _folded_item_count,
    _not_applicable_count,
    _pass_values,
    _resolve_val_monitor,
)

logger = logging.getLogger(__name__)


def _write_validation_csv_row(val_csv_file: str, val_row: dict[str, Any]) -> None:
    """Append one validation row, widening the header when new metric keys appear.

    The unchanged-keys path reads only the header line; the rows are read and
    the file rewritten only when the schema grows. Errors propagate (#713).
    """
    val_row = {**val_row, **seed_stamp()}
    val_csv_path = Path(val_csv_file)
    val_csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not val_csv_path.exists() or val_csv_path.stat().st_size == 0

    if write_header:
        # First write — create file with header from current keys
        all_fieldnames = list(val_row.keys())
        with open(val_csv_file, "w", newline="") as _vf:
            _vwriter = csv.DictWriter(_vf, fieldnames=all_fieldnames, extrasaction="ignore")
            _vwriter.writeheader()
            _vwriter.writerow(val_row)
    else:
        # Append — read only the header line; rows are needed solely
        # when the schema grows and the file is rewritten below.
        with open(val_csv_file, newline="") as _rf:
            existing_header = next(csv.reader(_rf), [])

        new_keys = [k for k in val_row if k not in existing_header]
        if new_keys:
            # Schema expanded — rewrite with unified header
            all_fieldnames = existing_header + new_keys
            with open(val_csv_file, newline="") as _rf:
                _rf.readline()  # skip old header
                old_reader = csv.DictReader(_rf, fieldnames=existing_header)
                existing_rows = list(old_reader)
            with open(val_csv_file, "w", newline="") as _vf:
                _vwriter = csv.DictWriter(
                    _vf,
                    fieldnames=all_fieldnames,
                    extrasaction="ignore",
                    restval="",
                )
                _vwriter.writeheader()
                _vwriter.writerows(existing_rows)
                _vwriter.writerow(val_row)
        else:
            # Same schema — simple append
            with open(val_csv_file, "a", newline="") as _vf:
                _vwriter = csv.DictWriter(
                    _vf,
                    fieldnames=existing_header,
                    extrasaction="ignore",
                    restval="",
                )
                _vwriter.writerow(val_row)


def summarise_validation(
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
    label="Validation",
):
    # Aggregate mean metrics — convert to Python scalars immediately to avoid
    # tensor string serialization in CSV (e.g. "tensor(0.24, device='cuda:0')")
    # Each key is divided by its own finite weight, so a NaN slice or a key
    # some batches never emitted no longer drags the column (#2545).
    avg_metrics, skipped = _pass_values(val_accum, val_finite, val_seen)
    _skips = {k: n for k, n in skipped.items() if n > 0}
    if _skips:
        logger.warning(
            "[VAL] Non-finite values left out of the mean, per metric (of %d "
            "samples): %s. The per-slice NaNs stay in the batch rows.",
            val_samples,
            ", ".join(f"{k}={n}" for k, n in sorted(_skips.items())),
        )
    # The all-non-finite guard below misses a monitor column that is all NaN
    # while psnr is finite. Warn here by name; the training loop raises once
    # the monitor stays non-finite for `patience` validations.
    _es_metric, _monitor_key = _resolve_val_monitor(pipeline, val_accum)
    if _monitor_key is not None:
        _apply_monitor_pos_inf(avg_metrics, _monitor_key, val_accum)
    if _monitor_key is not None and not math.isfinite(avg_metrics[_monitor_key]):
        logger.warning(
            "[VAL] early_stopping.metric '%s' (column '%s') has no finite value "
            "in this validation pass: %d of the %d samples that emitted it were "
            "non-finite. Selection and early stopping cannot use this pass.",
            _es_metric,
            _monitor_key,
            skipped[_monitor_key],
            round(val_seen.get(_monitor_key, 0.0)),
        )

    # [SSOT] Finalize summary metrics (FID, IS, etc.)
    # These metrics accumulate state during the loop and compute only once here
    summary_metrics = strategy.finalize_validation()
    if summary_metrics:
        avg_metrics.update(summary_metrics)

    # The other half of #181. `val_count == 0` above catches "every batch
    # raised". This catches the case that gets through it: batches SUCCEED,
    # so val_count > 0 and nothing looks wrong, but every metric they
    # produced is NaN. The run then writes an all-NaN row and exits 0.
    #
    # That state is not merely uninformative, it is unrecoverable: a NaN
    # monitor disarms `save_best` (gated on `math.isfinite`) and freezes
    # `wait_count` in `EarlyStoppingService.update`, so no checkpoint is
    # selected and early stopping can never trigger -- the #178 outcome.
    #
    # Reachable today: an arm whose data honours no normalization contract
    # gets NaN from the range resolver for every range-sensitive metric
    # (#180). A row with even ONE finite metric is left alone; individual
    # NaNs are a per-metric matter the outcome contract already handles.
    _numeric = {
        k: v
        for k, v in avg_metrics.items()
        if isinstance(v, (int, float)) and not describes_the_pass(k)
    }
    if _numeric and not any(math.isfinite(float(v)) for v in _numeric.values()):
        raise RuntimeError(
            f"Validation produced {val_count} successful batch(es) but EVERY "
            f"metric is non-finite: {sorted(_numeric)}.\n"
            "A run cannot select a checkpoint from this: the monitor is NaN, "
            "so `save_best` is skipped and early stopping never fires, and "
            "the run would otherwise train to its full budget and exit 0 "
            "with no best checkpoint.\n"
            "Most likely the data honours neither the [0, 1] nor the [-1, 1] "
            "normalization contract (#180) -- check the metrics log for a "
            "NOT APPLICABLE line naming `data_range_unresolved`, and declare "
            "`metrics.data_range` or normalize the pipeline output."
        )
    # Stamped after the all-non-finite guard, which these finite counts would defeat.
    avg_metrics["val_batches_failed"] = float(batch_counts["failed"])
    avg_metrics["val_batches_attempted"] = float(batch_counts["failed"] + batch_counts["succeeded"])
    # Exact names, not `<metric>_skipped`: the direction resolver matches
    # metric names as substrings, so `psnr_skipped` would rank as a psnr.
    avg_metrics["val_samples_skipped_max"] = float(max(skipped.values(), default=0))
    # Counts, so also after the guard. Looked up on the class: not every strategy has one.
    if record := getattr(type(strategy), "validation_record", None):
        avg_metrics.update(record(strategy))
    if _monitor_key is not None:
        avg_metrics["val_monitor_samples_skipped"] = float(skipped[_monitor_key])
        _apply_monitor_coverage(
            avg_metrics,
            _monitor_key,
            val_finite,
            val_seen,
            val_samples,
            n_not_applicable=_not_applicable_count(val_accum, _monitor_key),
            n_folded_items=_folded_item_count(val_accum, _monitor_key),
        )

    avg_metrics.update(null_space_alert_row(pipeline.config, avg_metrics, epoch))

    # Log results to console AFTER finalization so FID is included
    if logging_service:
        metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in avg_metrics.items()])
        logging_service.log_info(f"[VAL] Results: {metrics_str}")

    # Display (Phase 8: Robust Metrics View)
    display = " | ".join(
        [
            f"{k}: {v:.4f}"
            for k, v in avg_metrics.items()
            if any(
                x in k.lower()
                for x in [
                    "loss",
                    "psnr",
                    "ssim",
                    "nmse",
                    "error",
                    "fid",
                    "lpips",
                    "kid",
                    "hfen",
                ]
            )
        ][:8]
    )
    logger.info(f"[{label} Iter {iteration}] {display}")

    # TensorBoard validation logging
    if tb_writer:
        tb_writer.scalars(avg_metrics, iteration, "val")
        # One axis for the headline pair, so "did PSNR move because SSIM
        # moved" is readable without flipping between charts.
        tb_writer.grouped_scalars(
            "val/headline",
            {k: v for k, v in avg_metrics.items() if k in ("psnr", "ssim")},
            iteration,
        )
        # Remembered for the HParams dashboard written at close; the last
        # validation is the run's final score.
        for _k, _v in avg_metrics.items():
            tb_writer.record_hparam_metric(f"hparam/{_k}", _v)
        tb_writer.flush()  # Flush after validation

    # Write validation metrics to a dedicated CSV alongside training_metrics.csv. The row is already
    # reduced over ranks, and --validate-only hands every rank the path.
    if csv_file is not None and RankUtility.is_main_rank():
        val_csv_file = str(validation_csv_for(csv_file))
        val_row = {"iteration": iteration, "epoch": epoch, **avg_metrics}
        try:
            _write_validation_csv_row(val_csv_file, val_row)
            if logging_service:
                logging_service.log_info(
                    f"[VAL CSV] Saved {len(avg_metrics)} metrics → {val_csv_file}"
                )
        except Exception as _vce:
            # FATAL (#713). This is the ONLY file carrying validation numbers
            # -- `training_metrics.csv` declares `val_*` columns it never
            # populates (#481) -- and `final_metrics.best` is folded from it.
            # A swallowed failure here produces a run with zero persisted
            # validation metrics that still reports success, which is exactly
            # the "validation never ran" reading #481 was about. Failing here
            # costs one validation pass, not the budget.
            if logging_service:
                logging_service.log_error(f"[VAL CSV] Failed to write: {_vce}")
            raise RuntimeError(
                f"Could not write validation metrics to {val_csv_file}: {_vce}. "
                "This is the only surface carrying validation numbers, so "
                "continuing would train on with no record of them."
            ) from _vce
    return avg_metrics
