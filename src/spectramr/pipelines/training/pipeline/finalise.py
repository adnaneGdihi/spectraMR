"""Phases 11 and 12: stamp timing, write the summary and report, or record the failure."""

import logging
import time
from pathlib import Path
from typing import Any

from spectramr.core.seeding import run_seed
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.reporting.run_hook import maybe_run_reporting
from spectramr.pipelines.training.pipeline.run_artifacts import (
    _async_cuda_fault_hint,
    _format_duration,
    _write_hparams,
    _write_yield_marker,
)
from spectramr.pipelines.training.pipeline.run_summary import _emit_run_summary, _record_failed_run
from spectramr.pipelines.training.pipeline.state import PipelineRun
from spectramr.pipelines.training.validation.images import _drain_validation_images

logger = logging.getLogger(__name__)


def finalise_run(run: PipelineRun) -> dict[str, Any]:
    _is_rank_zero = run._is_rank_zero
    _per_case_sink = run._per_case_sink
    _report_recorder = run._report_recorder
    config = run.config
    logging_service = run.logging_service
    metrics_service = run.metrics_service
    paths = run.paths
    provenance = run.provenance
    result = run.result
    run_dir = run.run_dir
    run_start_perf = run.run_start_perf
    run_started_at = run.run_started_at
    # Stamp real wall-clock duration + throughput onto the result (the
    # loop only ever set training_time="N/A"). Computed from perf_counter
    # deltas + iteration counts — no GPU sync, safe outside the hot loop.
    duration_sec = time.perf_counter() - run_start_perf
    if isinstance(result, dict):
        iters = result.get("iterations_completed")
        result["training_time"] = _format_duration(duration_sec)
        result["duration_sec"] = round(duration_sec, 2)
        if isinstance(iters, int) and iters > 0 and duration_sec > 0:
            result["iterations_per_sec"] = round(iters / duration_sec, 3)
        # The whole-run figure above includes setup and validation; this is the step loop alone.
        loop_wait = result.get("loader_wait") or {}
        if loop_wait.get("wall_s"):
            result["train_iterations_per_sec"] = round(loop_wait["steps"] / loop_wait["wall_s"], 3)
        if result.get("wall_clock_yield") and _is_rank_zero:
            _write_yield_marker(run_dir, result, logger_=logging_service)

    # Validation PNGs are written by a worker thread; the report below and
    # the process teardown must both see them on disk. Covers the normal
    # finish, a wall-clock yield and validate-only (all fall through here).
    _drain_validation_images(metrics_service, logging_service)

    # ONE writer (#1685), and every write below it too. The sinks write
    # fixed, rank-independent paths (`report_cases/case_*.npz`,
    # `cases_index.json`, `run_summary.json`), so under DDP every rank raced
    # on the same files: a 4-rank run left one good archive and three
    # `Bad CRC-32`. `_is_rank_zero` is the config-driven owner already
    # resolved above and used for provenance; the process group
    # is still alive here -- every teardown site (`cleanup_distributed`,
    # `_destroy_process_group`, `DistributedContext.__exit__`) runs strictly
    # after `run_training_pipeline` returns -- so this is a real guard, not
    # a `not is_initialized()` no-op.
    #
    # Consequence, deliberate: non-zero ranks' cases are dropped rather than
    # merged. These are a handful of qualitative exemplars, not a metric.
    #
    # Safe to gate: unlike the device-inventory `all_gather_object` above,
    # nothing from here to the end of the block is a collective, so no rank
    # is stranded by skipping it.
    #
    # KNOWN LIMIT, stated rather than hidden: each rank validated its own
    # shard, so the cases and per-call rows written here are RANK 0'S SHARD,
    # not the world's. That is the same tradeoff `_drain_cascade_rows`
    # already makes and documents; a cross-rank gather of case arrays is
    # deliberately out of scope rather than approximated silently.
    if _is_rank_zero:
        if _report_recorder is not None:
            subdir = config.logging.report_cases.subdir
            _report_recorder.write(Path(paths["run_output_dir"]), subdir=subdir)
        if _per_case_sink is not None:
            _per_case_sink.write(Path(paths["run_output_dir"]))

    # Rendezvous before the reporting stage. Reporting is rank-0 only, so
    # this is not a read-after-write fence *between* ranks -- one
    # rank both writes and reads -- so its job is to hold the others until
    # rank 0's artifacts are on disk, and no rank returns from the pipeline
    # (and tears the process group down) with writes still in flight.
    #
    # It must stay at all-ranks indentation: moved inside the guard above,
    # rank 0 would block in the collective while no other rank ever arrives
    # -- an NCCL timeout, not a no-op, because the group is still alive here.
    # `RankUtility.barrier` is the existing owner of this primitive
    # (non-negotiable 17) and is a no-op when the group is absent or already
    # down.
    RankUtility.barrier()

    if _is_rank_zero:
        # Stamp a self-describing run-summary
        # JSON so post-hoc tooling (mosaic, ranking, dispatch logs) can
        # discover what the run was without re-parsing the YAML.
        #
        # ORDERING IS LOAD-BEARING -- this must stay *above* the reporting
        # hook. `run_summary.json` is one of the five artifacts the report
        # aggregator collects (`reporting/aggregator.py`), and two registered
        # plotters read it: `fig_1_16_run_summary_card` (present in all eight
        # task presets) and `fig_1_15_computational_profile` (five of eight).
        # Emitted after the hook, the file would not exist while the figures
        # are drawn and both would soft-skip. Anything added here that
        # reporting consumes belongs above the hook too.
        _emit_run_summary(
            config,
            run_dir=Path(paths["run_output_dir"]),
            result=result,
            seed=run_seed(),
            logger_=logger,
            provenance=provenance,
            started_at=run_started_at,
        )

        # End-of-training reporting hook.
        # Soft-fails by default so it cannot break a long run's wrap-up.
        #
        # Skipped on a wall-clock yield for two reasons. It would draw the
        # figure set of a FINISHED experiment from a model that is midway
        # through one; and it runs inside the save margin, so a report long
        # enough to reach the wall takes the launcher down with it before
        # the requeue is ever issued.
        if result.get("wall_clock_yield"):
            logger.info(
                "[WallClock] Skipping end-of-training reporting: this run "
                "yielded and is not finished."
            )
        else:
            maybe_run_reporting(config, run_dir=Path(paths["run_output_dir"]), logger_=logger)

    return result


def record_pipeline_failure(run: PipelineRun, e: Exception) -> dict[str, Any]:
    _is_rank_zero = run._is_rank_zero
    config = run.config
    logging_service = run.logging_service
    metrics_service = run.metrics_service
    provenance = run.provenance
    run_dir = run.run_dir
    run_start_perf = run.run_start_perf
    run_started_at = run.run_started_at
    tb_writer = run.tb_writer
    import traceback

    error_msg = f"Critical Training Error: {e}\n{traceback.format_exc()}"
    hint = _async_cuda_fault_hint(e)
    if hint:
        error_msg = f"{error_msg}\n{hint}"
    logging_service.log_error(error_msg)
    logger.error(error_msg, exc_info=True)
    # The failure path must not return with PNG writes still in flight.
    _drain_validation_images(metrics_service, logging_service)
    if tb_writer:
        _write_hparams(tb_writer, config)
        tb_writer.close()
    duration_sec = time.perf_counter() - run_start_perf
    return _record_failed_run(
        config,
        {
            "error": str(e),
            "error_type": type(e).__name__,
            "success": False,
            "training_time": _format_duration(duration_sec),
            "duration_sec": round(duration_sec, 2),
        },
        run_dir=run_dir,
        write=_is_rank_zero,
        seed=run_seed(),
        provenance=provenance,
        started_at=run_started_at,
    )
