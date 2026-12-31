"""Phase 10: build `TrainingLoop` and run it, validate-only, and the held-out pass."""

from typing import Any

from spectramr.core.run_artifacts import scores_test_pass_only
from spectramr.pipelines.training.calibration import _finish_residual_calibration
from spectramr.pipelines.training.pipeline.run_artifacts import _write_hparams
from spectramr.pipelines.training.pipeline.state import PipelineRun
from spectramr.pipelines.training.post_run import (
    _run_held_out_test_pass,
    _run_test_only,
    _validate_only_result,
)


def run_loop_phase(run: PipelineRun, TrainingLoop: Any) -> None:  # noqa: N803
    _parameter_free = run._parameter_free
    _resume_record = run._resume_record
    checkpoint_service = run.checkpoint_service
    config = run.config
    is_sanity_check = run.is_sanity_check
    logging_service = run.logging_service
    metrics_service = run.metrics_service
    model_type = run.model_type
    paths = run.paths
    pipeline = run.pipeline
    resumed_early_stopping = run.resumed_early_stopping
    start_iteration = run.start_iteration
    strategy = run.strategy
    tb_writer = run.tb_writer
    validate_only = run.validate_only
    loop = TrainingLoop(
        strategy,
        pipeline,
        config,
        model_type,
        tb_writer=tb_writer,
        logging_service=logging_service,
        output_paths=paths,
        checkpoint_service=checkpoint_service,
        metrics_service=metrics_service,
        is_sanity_check=is_sanity_check,
    )
    if validate_only:
        weights = (_resume_record or {}).get("resolved_checkpoint") or getattr(
            config.model, "checkpoint_path", None
        )
        if scores_test_pass_only(config):
            result = _run_test_only(
                loop,
                pipeline,
                strategy,
                config,
                paths,
                start_iteration,
                weights,
                parameter_free=_parameter_free,
            )
        else:
            # One pass on the resumed weights, through the loop's own evaluate()
            # so it grades exactly what an in-training validation would.
            result = _validate_only_result(
                loop,
                paths,
                start_iteration,
                weights,
                logging_service,
                parameter_free=_parameter_free,
            )
            _finish_residual_calibration(strategy, result, logging_service)
            _run_held_out_test_pass(
                loop, pipeline, strategy, config, paths, result, is_sanity_check=is_sanity_check
            )
    else:
        result = loop.run(
            start_iteration=start_iteration,
            early_stopping_state=resumed_early_stopping,
            condition_state=run.resumed_condition_state,
            resumed_from=(_resume_record or {}).get("resolved_checkpoint"),
        )
        _run_held_out_test_pass(
            loop, pipeline, strategy, config, paths, result, is_sanity_check=is_sanity_check
        )
    if tb_writer:
        _write_hparams(tb_writer, config)
        tb_writer.close()
    run.result = result
