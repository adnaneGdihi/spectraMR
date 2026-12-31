"""Phase 8: parameter-free check, checkpoint resume, residual binding."""

import logging
from pathlib import Path
from typing import Any

from spectramr.core.parameter_free import require_parameter_free_run, strategy_builds_no_optimizer
from spectramr.core.seeding import run_seed
from spectramr.infrastructure.checkpointing.layout import CheckpointLayout
from spectramr.pipelines.training.pipeline.resume_io import (
    _RESUME_DISCOVERY_MODES,
    _discover_resume_checkpoint,
    _stamp_resume_record,
)
from spectramr.pipelines.training.pipeline.run_summary import _record_failed_run
from spectramr.pipelines.training.pipeline.state import Halt, PipelineRun

logger = logging.getLogger(__name__)


def resume_run(run: PipelineRun) -> Halt | None:
    _is_rank_zero = run._is_rank_zero
    checkpoint_layout = run.checkpoint_layout
    checkpoint_service = run.checkpoint_service
    config = run.config
    generator = run.generator
    logging_service = run.logging_service
    output_dir = run.output_dir
    pipeline = run.pipeline
    provenance = run.provenance
    resume_path = run.resume_path
    run_dir = run.run_dir
    run_started_at = run.run_started_at
    seed = run_seed()
    strategy = run.strategy
    validate_only = run.validate_only
    # 9. Resume from Checkpoint (if requested)
    #
    # `auto` RAISES on an empty directory; `if-present` starts fresh instead.
    # The chain spelling has to be the second one: every link of a wall-clock
    # chain runs the identical command, so link 1 has nothing to resume from
    # while links 2..N do — and softening `auto` would delete the only spelling
    # that can still tell you your checkpoints went missing.
    start_iteration = 0
    resumed_early_stopping: dict[str, Any] | None = None
    resumed_condition_state: dict[str, Any] | None = None
    _resume_record: dict[str, Any] = {}
    # A declared parameter-free solver is graded, never trained or resumed.
    try:
        _parameter_free = require_parameter_free_run(
            generator,
            validate_only=validate_only,
            resume=resume_path,
            builds_no_optimizer=strategy_builds_no_optimizer(type(strategy)),
        )
    except ValueError as e:
        logging_service.log_error(f"[Parameter-free] {e}")
        return Halt(
            _record_failed_run(
                config,
                {"error": str(e), "error_type": type(e).__name__, "success": False},
                run_dir=run_dir,
                write=_is_rank_zero,
                seed=seed,
                provenance=provenance,
                started_at=run_started_at,
            )
        )
    if resume_path:
        try:
            _resume_mode = str(resume_path).strip()
            _resume_path: str | None = _resume_mode

            if _resume_mode in _RESUME_DISCOVERY_MODES:
                checkpoint_dir = str(CheckpointLayout.for_run(output_dir).directory)
                latest = _discover_resume_checkpoint(output_dir, logging_service)
                if latest is None and _resume_mode == "auto":
                    raise FileNotFoundError(
                        f"No checkpoint found in {checkpoint_dir} for auto-resume: it "
                        "holds no checkpoint of any version. Use --resume if-present to "
                        "start fresh on an empty directory (the wall-clock chain spelling)."
                    )
                _resume_path = str(latest) if latest else None
            elif not Path(_resume_mode).exists():
                # A typo resolves to neither a mode nor a file, and must raise
                # rather than be read as a path (non-negotiable 3).
                raise ValueError(
                    f"--resume {_resume_mode!r} is neither an existing checkpoint "
                    f"nor a known discovery mode "
                    f"({', '.join(sorted(_RESUME_DISCOVERY_MODES))})."
                )

            if _resume_path is None:
                logging_service.log_info(
                    f"[Resume] No checkpoint under {output_dir}/checkpoints; "
                    f"--resume {_resume_mode} starts this run FRESH at iteration 0."
                )
                _resume_record = {
                    "declared": _resume_mode,
                    "resolved_checkpoint": None,
                    "outcome": "fresh",
                    "start_iteration": 0,
                }
            else:
                if _resume_mode in _RESUME_DISCOVERY_MODES:
                    logging_service.log_info(
                        f"[Resume] Discovered latest checkpoint: {_resume_path}"
                    )

                # The runtime selects the checkpoint adapter: without it a ZeRO run's
                # optimizer partitions in the tag directory are never read and the resume
                # still reports success.
                resumed = checkpoint_service.resume(
                    _resume_path,
                    pipeline,
                    strategy=strategy,
                    parallel=getattr(pipeline, "parallel", None),
                    config=config,
                    validate_only=validate_only,
                )
                start_iteration = resumed.step
                resumed_early_stopping = resumed.early_stopping
                resumed_condition_state = resumed.condition_controller
                _resume_record = {
                    "declared": _resume_mode,
                    "resolved_checkpoint": _resume_path,
                    "outcome": "restored",
                    "checkpoint_layout": checkpoint_layout,
                    "start_iteration": start_iteration,
                    "epoch": resumed.epoch,
                    "checkpoint_reason": resumed.reason,
                    "data_position": resumed.data_position,
                    "early_stopping": (
                        None
                        if resumed_early_stopping is None
                        else "restored"
                        if "wait_count" in resumed_early_stopping
                        else "best seeded by the converter"
                    ),
                }
                logging_service.log_info(
                    f"[Resume] Restored from checkpoint: epoch={resumed.epoch}, "
                    f"step={start_iteration} (written for {resumed.reason!r})"
                )
        except Exception as e:
            logging_service.log_error(f"[Resume] Checkpoint load error: {e}")
            logger.error("Resume checkpoint load failed", exc_info=True)
            return Halt(
                _record_failed_run(
                    config,
                    {
                        "error": f"Resume failed: {e}",
                        "error_type": type(e).__name__,
                        "success": False,
                    },
                    run_dir=run_dir,
                    write=_is_rank_zero,
                    seed=seed,
                    provenance=provenance,
                    started_at=run_started_at,
                )
            )

    # A resume is a fact about the run that provenance.json cannot carry: it is
    # written at stage 8, before this decision exists. Stamped here so a reader
    # can tell a fresh link of a chain from a restored one (non-negotiable 8).
    # Rank-gated: the stamper is a read-modify-write on one shared path, so an
    # ungated call has every rank appending — four entries per link on a 4-rank
    # arm, or a torn read that fails open and records nothing. The process-group
    # arms are the ones that chain, so this is the production path.
    if _resume_record and _is_rank_zero:
        _stamp_resume_record(run_dir, _resume_record, logger_=logging_service)

    # A Stage A residual pass is keyed by the one checkpoint it grades (diffusion only).
    _bind_residual = getattr(strategy, "bind_residual_checkpoint", None)
    if callable(_bind_residual):
        from spectramr.domain.exceptions import ConfigurationError

        try:
            _bind_residual(
                _resume_record.get("resolved_checkpoint")
                or getattr(config.model, "checkpoint_path", None),
                validate_only=validate_only,
            )
        except ConfigurationError as e:
            logging_service.log_error(f"[Residual] {e}")
            return Halt(
                _record_failed_run(
                    config,
                    {"error": str(e), "error_type": type(e).__name__, "success": False},
                    run_dir=run_dir,
                    write=_is_rank_zero,
                    seed=seed,
                    provenance=provenance,
                    started_at=run_started_at,
                )
            )
    run._parameter_free = _parameter_free
    run._resume_record = _resume_record
    run.resumed_early_stopping = resumed_early_stopping
    run.resumed_condition_state = resumed_condition_state
    run.start_iteration = start_iteration
