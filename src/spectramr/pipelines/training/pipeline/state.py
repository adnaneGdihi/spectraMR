"""The context the phases of `run_training_pipeline` share, and the value an early return carries."""

import dataclasses
from typing import Any


@dataclasses.dataclass(slots=True)
class PipelineRun:
    """What the phases of `run_training_pipeline` hand to each other, filled phase by phase."""

    config: Any
    device: Any
    is_sanity_check: Any
    resume_path: Any
    env: Any
    strategy: Any
    allow_status: Any
    validate_only: Any
    validate_only_declared: Any = dataclasses.field(init=False)
    health_report: Any = dataclasses.field(init=False)
    run_start_perf: Any = dataclasses.field(init=False)
    run_started_at: Any = dataclasses.field(init=False)
    checkpoint_service: Any = dataclasses.field(init=False)
    logging_service: Any = dataclasses.field(init=False)
    metrics_service: Any = dataclasses.field(init=False)
    provenance: Any = dataclasses.field(init=False, default=None)
    provenance_files: list[Any] = dataclasses.field(init=False, default_factory=list)
    checkpoint_layout: Any = dataclasses.field(init=False)
    generator: Any = dataclasses.field(init=False)
    pipeline: Any = dataclasses.field(init=False)
    _is_rank_zero: Any = dataclasses.field(init=False)
    _resolved_rank: Any = dataclasses.field(init=False)
    model_type: Any = dataclasses.field(init=False)
    output_dir: Any = dataclasses.field(init=False)
    paths: Any = dataclasses.field(init=False)
    run_dir: Any = dataclasses.field(init=False)
    _parameter_free: Any = dataclasses.field(init=False)
    _resume_record: Any = dataclasses.field(init=False)
    resumed_early_stopping: Any = dataclasses.field(init=False)
    resumed_condition_state: Any = dataclasses.field(init=False)
    start_iteration: Any = dataclasses.field(init=False)
    _per_case_sink: Any = dataclasses.field(init=False)
    _report_recorder: Any = dataclasses.field(init=False)
    tb_writer: Any = dataclasses.field(init=False)
    result: Any = dataclasses.field(init=False)


@dataclasses.dataclass(frozen=True, slots=True)
class Halt:
    """An early return of the pipeline: the result the caller gets."""

    result: dict[str, Any]
