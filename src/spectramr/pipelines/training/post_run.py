"""What the pipeline does after the loop: validate-only grading, and the held-out pass."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spectramr.core.run_artifacts import scores_test_pass_only
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.pipelines.validation_evidence import (
    ValidationTally,
    is_validation_evidence,
    validation_failure_reason,
)

logger = logging.getLogger(__name__)


def _run_held_out_test_pass(
    loop: Any,
    pipeline: Any,
    strategy: Any,
    config: Any,
    paths: Any,
    result: Any,
    *,
    is_sanity_check: bool,
) -> None:
    """Score ``data.source.test_index_path`` once the run has finished and stamp the result.

    Every rank takes part (the pass reduces across ranks); a yielded, failed or sanity run has no
    final weights to grade, and a declared test set that cannot be scored raises rather than leave
    a run that looks tested.
    """
    from spectramr.infrastructure.builders.directors.test_split import declares_test_set

    if (
        is_sanity_check
        or not isinstance(result, dict)
        or result.get("wall_clock_yield")
        or result.get("success") is False
        or not declares_test_set(config)
    ):
        return
    if config.data.source.test_pass == "infer" and not result.get("validate_only"):
        logger.info(
            "[TestPass] data.source.test_pass=infer: the held-out test set is scored only by "
            "`spectramr infer --test-split`, not at the end of training."
        )
        return
    from spectramr.pipelines.test_pass import run_test_pass

    summary = run_test_pass(
        loop,
        pipeline,
        strategy,
        config,
        Path(paths["run_output_dir"]),
        iteration=int(
            result["resumed_step"]
            if result.get("validate_only")
            else result.get("iterations_completed") or 0
        ),
        weights=(
            str(result["weights"])
            if result.get("validate_only")
            else "best"
            if result.get("best_weights_restored")
            else "final"
        ),
        weights_iteration=(
            result["resumed_step"]
            if result.get("validate_only")
            else result.get("best_iteration")
            if result.get("best_weights_restored")
            else None
        ),
        write=RankUtility.is_main_rank(),
    )
    if summary is not None:
        result["test_metrics"] = summary["metrics"]


def refuse_test_pass_only(config: Any, *, validate_only: bool, is_sanity_check: bool) -> None:
    """Refuse ``training.test_pass_only`` where the run would score nothing or skip a needed pass."""
    if not scores_test_pass_only(config):
        return
    from spectramr.config.schemas.residual_sampling import residual_calibrating
    from spectramr.infrastructure.builders.directors.test_split import declares_test_set

    if is_sanity_check:
        reason = "a sanity-check run skips the held-out test pass"
    elif not validate_only:
        reason = "it grades a checkpoint and needs validate_only"
    elif not declares_test_set(config):
        reason = "the arm declares no held-out test set (data.source.test_index_path)"
    elif residual_calibrating(getattr(config.validation, "sampling", None)):
        reason = "a residual calibration is fitted on the validation pass it would skip"
    else:
        return
    raise ValueError(f"training.test_pass_only: {reason}.")


def _graded_weights(weights: Any, *, parameter_free: bool) -> Any:
    """The weights a grading run names; raises when there are none and the model needs some."""
    if parameter_free:
        weights = weights or "none: parameter-free model"
    if not weights:
        raise ValueError(
            "--validate-only needs weights to grade: pass --resume <checkpoint> "
            "(a path, or 'auto' with checkpoints under the run's output_dir) or "
            "declare model.checkpoint_path."
        )
    return weights


def _run_test_only(
    loop: Any,
    pipeline: Any,
    strategy: Any,
    config: Any,
    paths: Any,
    start_iteration: int,
    weights: Any,
    *,
    parameter_free: bool = False,
) -> dict[str, Any]:
    """The held-out test pass alone, on resumed weights; its metrics decide success."""
    weights = _graded_weights(weights, parameter_free=parameter_free)
    # A cadence counted in validation passes must stand where it would after the skipped one.
    strategy.note_skipped_validation()
    result: dict[str, Any] = {
        "validate_only": True,
        "iterations_completed": 0,
        "resumed_step": int(start_iteration),
        "best_metrics": {},
        "weights": str(weights),
        "parameter_free": parameter_free,
    }
    _run_held_out_test_pass(
        loop, pipeline, strategy, config, paths, result, is_sanity_check=False
    )
    result["success"] = is_validation_evidence(result.get("test_metrics"))
    if not result["success"]:
        result["error"] = "The held-out test pass produced no finite metric."
    return result


def _validate_only_result(
    loop: Any,
    output_paths: Any,
    start_iteration: int,
    weights: Any,
    logging_service: Any,
    *,
    parameter_free: bool = False,
) -> dict[str, Any]:
    """One validation pass on resumed weights, written like an in-training pass.

    Refuses to grade untrained weights: without a resolved checkpoint or a
    declared ``model.checkpoint_path`` the pass would score the initialisation
    and report success (non-negotiable 3). The one exception is a model that
    declares itself parameter-free (:mod:`spectramr.core.parameter_free`): a
    classical solver has no weights, and the pass grades the solver itself.
    """
    weights = _graded_weights(weights, parameter_free=parameter_free)
    csv_file = None
    if isinstance(output_paths, Mapping) and output_paths.get("csv_log_file"):
        csv_file = output_paths["csv_log_file"]
    metrics = loop.evaluate(iteration=start_iteration, epoch=0, csv_file=csv_file)
    if logging_service:
        logging_service.log_info(
            f"[Validate-only] {len(metrics)} metrics at iteration {start_iteration} "
            f"from {weights}; no optimizer step was taken."
        )
    # The same verdict the training loop applies: a pass that measured nothing
    # has not graded the weights (#181).
    tally = ValidationTally()
    tally.record(metrics)
    reason = validation_failure_reason(tally)
    return {
        "success": reason is None,
        **({} if reason is None else {"error": reason}),
        "validate_only": True,
        "iterations_completed": 0,
        # The step the loaded checkpoint carries; the passes are stamped with it, not with 0.
        "resumed_step": int(start_iteration),
        "best_metrics": dict(metrics),
        "weights": str(weights),
        "parameter_free": parameter_free,
        **tally.as_result_fields(),
    }
