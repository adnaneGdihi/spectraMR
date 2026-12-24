"""Phase 0: normalise the config, refuse an unlaunchable arm, resolve `validate_only`."""

import logging
from typing import Any

from spectramr.config.seed_admission import refuse_uncontrolled_seeds
from spectramr.config.settings import TrainingSettings
from spectramr.pipelines.training.calibration import _calibration_split_if_calibrating
from spectramr.pipelines.training.pipeline.state import PipelineRun
from spectramr.pipelines.training.post_run import refuse_test_pass_only

logger = logging.getLogger(__name__)


class ExperimentStatusRefusedError(RuntimeError):
    """Raised when an arm's own ``metadata.status`` says it cannot produce a result."""


def _refuse_unlaunchable_status(config: Any, allow_status: str | None = None) -> str | None:
    """Refuse to launch an arm whose metadata says its mechanism is not there.

    ~190 inprogress arms admitted in free text that their mechanism was
    unimplemented, inert or blocked, and nothing read the text: the arm trained,
    reported a number, and the number read as the mechanism's result (CLAUDE.md
    non-negotiable 16). ``metadata.status`` is now a closed vocabulary
    (``EXPERIMENT_STATUSES``) and the statuses in ``LAUNCH_REFUSED_STATUSES``
    are refused here, before the container is built, unless ``allow_status``
    names the status explicitly (a wiring smoke of a stub is a legitimate run;
    a silent one is not).

    Returns:
        The status (``None`` when the arm declares none), for the provenance stamp.
    """
    from spectramr.config.schemas.base import LAUNCH_REFUSED_STATUSES

    metadata = getattr(config, "metadata", None)
    status = getattr(metadata, "status", None) if metadata is not None else None
    if status in LAUNCH_REFUSED_STATUSES and allow_status != status:
        reason = getattr(metadata, "status_reason", None)
        raise ExperimentStatusRefusedError(
            f"metadata.status={status!r}"
            + (f" ({reason})" if reason else "")
            + ": this arm's own metadata says its mechanism cannot produce a result "
            "today, so a number from this run would be read as something it is not. "
            f"Refusing to launch. Pass --allow-status {status} to run it anyway as a "
            "wiring / smoke exercise (the status is stamped into provenance either way)."
        )
    return status


def admit_run(run: PipelineRun) -> None:
    allow_status = run.allow_status
    config = run.config
    validate_only = run.validate_only
    # Normalize a dict config FIRST (before any attribute access). Route through
    # settings_from_dict so the coil-processing bridges + model_type check run —
    # a raw TrainingSettings(**config) would skip those dict-level transforms
    # (pitfall #15).
    if isinstance(config, dict):
        config = TrainingSettings.settings_from_dict(config)
    config = _calibration_split_if_calibrating(config)
    # Ablation and tuning call this in-process; reports from an earlier run must not
    # reach this run's provenance.
    from spectramr.data.staging import clear_recorded_reports

    clear_recorded_reports()

    # 0-. Status gate: an arm whose own metadata says it cannot produce a result
    # does not run. Before seeding, container
    # or model, so a refused launch costs nothing.
    experiment_status = _refuse_unlaunchable_status(config, allow_status)
    if experiment_status is not None:
        logger.info("[Pipeline] metadata.status=%s", experiment_status)
    refuse_uncontrolled_seeds(config)
    # An evaluation-only arm declares the CLI flag in its YAML; either source turns it on.
    # ``training`` is an optional block; a config without one declares nothing here.
    validate_only_declared = config.training is not None and bool(config.training.validate_only)
    validate_only = bool(validate_only) or validate_only_declared
    refuse_test_pass_only(
        config, validate_only=validate_only, is_sanity_check=run.is_sanity_check
    )
    run.config = config
    run.validate_only = validate_only
    run.validate_only_declared = validate_only_declared
