"""`run_training_pipeline`, the composition root of a training run, as an ordered run of phases."""

from typing import Any

from spectramr.infrastructure.training.precision_reconciliation import scoped_to_run
from spectramr.pipelines.training.pipeline.admission import admit_run
from spectramr.pipelines.training.pipeline.bootstrap_phase import bootstrap_run
from spectramr.pipelines.training.pipeline.environment import build_environment, resolve_identity
from spectramr.pipelines.training.pipeline.execute import run_loop_phase
from spectramr.pipelines.training.pipeline.finalise import finalise_run, record_pipeline_failure
from spectramr.pipelines.training.pipeline.observers import open_observers
from spectramr.pipelines.training.pipeline.outputs import close_staging, prepare_outputs
from spectramr.pipelines.training.pipeline.resume import resume_run
from spectramr.pipelines.training.pipeline.seeding import reseed_data_stream, seed_and_check_health
from spectramr.pipelines.training.pipeline.state import PipelineRun
from spectramr.pipelines.training.pipeline.strategy_phase import build_strategy


def run_training_pipeline(
    config: Any,
    device: str | None = None,
    is_sanity_check: bool = False,
    resume_path: str | None = None,
    env: Any | None = None,
    strategy: Any | None = None,
    allow_status: str | None = None,
    validate_only: bool = False,
) -> dict[str, Any]:
    """Run the complete training pipeline using Strategy Pattern.

    Acts as the Composition Root for the training process.

    Args:
        config: TrainingSettings configuration object (or a dict, normalized via
            ``settings_from_dict``).
        device: Device override (cuda/cpu/auto).
        is_sanity_check: If True, run in sanity-check (overfit) mode.
        resume_path: Path to checkpoint for resume, or 'auto' to find latest.
        env: Optional pre-built :class:`TrainingEnvironment` (scripting / in-process
            path). When provided, the config-driven ``TrainingEnvironmentDirector``
            is skipped and this environment drives the SAME loop. Container,
            services, and provenance are still built unconditionally.
        strategy: Optional pre-built training strategy. When provided, the
            ``TrainingStrategyFactory`` is skipped. Defaults to ``None`` — the
            recommended scripting path injects ``env`` only and lets the pipeline
            resolve the strategy from ``config.training``.
        allow_status: Name of a launch-refused ``metadata.status`` to run anyway
            (``needs_implementation`` / ``inert`` / ``blocked``), for wiring
            smokes. Anything else leaves the refusal in force.
    """
    run = PipelineRun(
        config=config,
        device=device,
        is_sanity_check=is_sanity_check,
        resume_path=resume_path,
        env=env,
        strategy=strategy,
        allow_status=allow_status,
        validate_only=validate_only,
    )
    with scoped_to_run():
        try:
            admit_run(run)
            halt = seed_and_check_health(run)
            if halt is not None:
                return halt.result
            bootstrap_run(run)
            halt = build_environment(run)
            if halt is not None:
                return halt.result
            resolve_identity(run)
            build_strategy(run)
            prepare_outputs(run)
            reseed_data_stream(run)
            halt = resume_run(run)
            if halt is not None:
                return halt.result
            open_observers(run)

            # 10. Execute Loop, through the TrainingLoop seam. Lazy import: training_loop
            # imports its loop helpers from this module at import time.
            from spectramr.pipelines.training import TrainingLoop

            try:
                run_loop_phase(run, TrainingLoop)
                return finalise_run(run)
            except Exception as e:
                return record_pipeline_failure(run, e)
        finally:
            close_staging(run)
