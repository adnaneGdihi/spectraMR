"""The end-of-run metrics summary."""

from __future__ import annotations

import json
from pathlib import Path

from spectramr.pipelines.training.best_metrics import (
    _extract_es_best,
    _extract_es_best_iter,
    _summarise_best_metrics_from_csv,
)
from spectramr.pipelines.training.loop.context import LoopContext


def write_final_metrics(ctx: LoopContext, iteration) -> None:
    best_checkpoint_error = ctx.best_checkpoint_error
    config = ctx.config
    diverged_at = ctx.diverged_at
    early_stopping_service = ctx.early_stopping_service
    final_loss = ctx.final_loss
    is_main_process = ctx.is_main_process
    logging_service = ctx.logging_service
    loss_schedule_controller = ctx.loss_schedule_controller
    output_paths = ctx.output_paths
    # Reporting is not invoked here: `pipelines/train.py::_maybe_run_reporting`
    # is the one end-of-training report path, and it runs after this function
    # returns so that it reads the `final_metrics.json` written below.

    # =====================================================================
    # Write per-arm final_metrics.json — campaign-aggregator contract.
    # =====================================================================
    # Hoisted out of the `try` so the RETURN below can carry it: `train.py`
    # reads `result.get("best_metrics")` for `run_summary.json` (#481).
    best_metrics: dict[str, float] = {}
    try:
        if output_paths and output_paths.get("run_output_dir") and is_main_process:
            run_dir = Path(output_paths["run_output_dir"])
            csv_path = output_paths.get("csv_log_file")
            # [#586] Window the CSV to THIS run. ``training_metrics.csv`` is
            # appended to by every run writing into this output dir, so an
            # unwindowed pass reports whichever run happened to score best.
            # ``iteration`` is the last iteration this run reached.
            best_metrics = (
                _summarise_best_metrics_from_csv(csv_path, final_iteration=iteration)
                if csv_path
                else {}
            )
            # `_summarise_best_metrics_from_csv` folds the validation CSV in too, so
            # `best` carries the `val_*` keys the early-stopping monitor selects on (#481).
            _meta = getattr(config, "metadata", None)
            payload = {
                "schema_version": "1",
                "experiment_name": getattr(_meta, "name", None),
                "best": best_metrics,
                "final_loss": final_loss,
                "early_stopping_best_value": _extract_es_best(early_stopping_service),
                "early_stopping_best_iteration": _extract_es_best_iter(early_stopping_service),
                # Provenance (#15): every loss-schedule fire / rollback, so a
                # dynamic loss curriculum is auditable rather than inferred.
                "loss_schedule_events": (
                    list(loss_schedule_controller.events)
                    if loss_schedule_controller is not None
                    else []
                ),
                "csv_log_file": str(csv_path) if csv_path else None,
                # None on a healthy run. Non-null means the best file is
                # MISSING and why -- a log warning alone reads
                # identically to "the metric never improved" (#713).
                "best_checkpoint_error": best_checkpoint_error,
                "diverged_at_iteration": diverged_at,
            }
            target = run_dir / "final_metrics.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, indent=2, default=str))
            if logging_service:
                logging_service.log_info(f"✓ Wrote final_metrics.json: {target}")
    except Exception as e:
        # FATAL (#713). `final_metrics.json` is the per-arm contract the campaign
        # aggregator reads; a run that trained fine but wrote no summary is
        # indistinguishable downstream from a run that produced nothing, and the
        # only trace was a warning in a log nobody re-reads. Everything expensive
        # is already done at this point, so failing here costs no GPU time -- it
        # just refuses to call an unreportable run a success.
        if logging_service:
            logging_service.log_error(f"Failed to write final_metrics.json: {e}")
        raise RuntimeError(
            f"Training completed but final_metrics.json could not be written to "
            f"{output_paths.get('run_output_dir') if output_paths else '<unset>'}: {e}. "
            "The run's headline artifact is missing, so its results are not "
            "reportable; refusing to exit successfully."
        ) from e
    ctx.best_metrics = best_metrics
