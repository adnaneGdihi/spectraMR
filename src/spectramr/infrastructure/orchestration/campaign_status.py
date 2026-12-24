"""Per-experiment status record of a campaign (see ``campaign_state`` for the campaign-level state)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

__all__ = ["ExperimentStatus", "StatusType"]

StatusType = Literal[
    "pending",
    "submitted",
    "running",
    "completed",
    "failed",
    "cancelled",
    "timeout",
    # The job ended, but its run is mid-conversion; polled again until converted.
    "conversion_pending",
]


# ── Per-experiment status ────────────────────────────────────────────


class ExperimentStatus(BaseModel):
    """Status of a single experiment within a campaign."""

    model_config = {"extra": "allow"}

    name: str
    config_path: str
    role: str = "variant"
    slurm_job_id: int | None = None
    #: Array-task index within ``slurm_job_id`` for ``execution: array``
    #: campaigns, where every arm shares ONE array job id and is distinguished
    #: by its task index (the sacct element is ``<slurm_job_id>_<array_task_id>``).
    #: ``None`` for parallel / sequential arms (each has its own job id).
    array_task_id: int | None = None
    status: StatusType = "pending"
    submit_time: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    wall_time_seconds: float | None = None
    exit_code: int | None = None

    # Result paths
    output_dir: str | None = None
    checkpoint_path: str | None = None
    metrics_csv_path: str | None = None
    #: ``validation_batches*.csv`` files (rank 0 first): one row per slice per
    #: pass, the only validation source the evaluator pairs across arms (#2478).
    slice_rows_paths: list[str] = Field(default_factory=list)

    # Sequential campaign support
    stage_group: str | None = Field(
        default=None,
        description="Stage group this experiment belongs to (sequential campaigns)",
    )
    depends_on_jobs: list[int] = Field(
        default_factory=list,
        description="SLURM job IDs this experiment depends on (afterok)",
    )

    # Aggregated best metrics (populated after training)
    best_metrics: dict[str, float] = Field(default_factory=dict)

    # Per-sample metric arrays (populated during evaluation)
    per_sample_metrics_path: str | None = None

    # Freeform tags
    tags: dict[str, str] = Field(default_factory=dict)
    error_message: str | None = None

    @property
    def is_terminal(self) -> bool:
        """Return True if the experiment is in a terminal state."""
        return self.status in ("completed", "failed", "cancelled", "timeout")

    @property
    def is_evaluable(self) -> bool:
        """Return True if the experiment completed and has a checkpoint."""
        return self.status == "completed" and self.checkpoint_path is not None
