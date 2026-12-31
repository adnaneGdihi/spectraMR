"""Per-arm eligibility checks for ``campaign infer``: why an arm cannot be graded, or ``None``."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

from spectramr.infrastructure.checkpointing.select import best_then_latest, select
from spectramr.infrastructure.validation.resolved_config_rebuild import (
    regrade_artifact,
    regrade_declared,
    regrade_settings,
)


def _resolve_config(recorded: str, base_dir: Path) -> str | None:
    """The recorded config path, else the same ``experiments/...`` tail under ``base_dir``."""
    if Path(recorded).is_file():
        return recorded
    tail = recorded.split("/experiments/", 1)
    local = base_dir / "experiments" / tail[1] if len(tail) == 2 else None
    return str(local) if local is not None and local.is_file() else None


def _checkpoint(run_dir: Path) -> tuple[Path | None, str | None]:
    """The weights the arm's own test pass scored (``test_metrics.json``), else best-then-latest.

    A run whose best weights were not restored scored its final ones, so grading ``best`` would
    compare two different networks.
    """
    scored = None
    with contextlib.suppress(OSError, ValueError, AttributeError):  # no summary: best-then-latest
        scored = json.loads((run_dir / "test_metrics.json").read_text()).get("weights")
    if scored == "final":
        latest = select(run_dir, "latest")
        return latest, "latest (the training test pass scored the final weights)"
    return best_then_latest(run_dir)


def _scored_manifest(run_dir: Path) -> str | None:
    try:
        manifest = json.loads((run_dir / "test_metrics.json").read_text()).get("manifest")
    except (OSError, ValueError, AttributeError):
        return None
    return str(manifest) if manifest else None


def _frozen_config_missing(checkpoint: Path) -> str | None:
    """Why the task could not rebuild the settings ``checkpoint`` trained under, or ``None``."""
    try:
        regrade_artifact(checkpoint)
    except (OSError, ValueError) as exc:
        return str(exc)
    return None


def _legacy_defect(checkpoint: Path, value: int | None) -> str | None:
    """Why ``--legacy-checkpoint-timesteps value`` cannot apply to this arm's frozen config."""
    if value is None:
        return None
    from spectramr.infrastructure.validation.inference_settings import (
        LEGACY_TIMESTEPS_FLAG,
        legacy_override_defects,
    )

    declared, _ = regrade_declared(checkpoint)
    defects = legacy_override_defects(declared, value)
    return f"{LEGACY_TIMESTEPS_FLAG} {value}: {defects[0]}" if defects else None


def _pe_gap_defect(checkpoint: Path, value: str | None) -> str | None:
    """Why ``--pe-gap-rule value`` cannot apply to this arm's frozen config."""
    if value is None:
        return None
    from spectramr.infrastructure.validation.inference_settings import (
        PE_GAP_RULE_FLAG,
        pe_gap_override_defects,
    )

    model = regrade_declared(checkpoint)[0].get("model") or {}
    defects = pe_gap_override_defects(
        model.get("model_type"), model.get("model_kwargs") or {}, value
    )
    return f"{PE_GAP_RULE_FLAG} {value}: {defects[0]}" if defects else None


def _reverse_defect(checkpoint: Path, mode: str | None, observed_input: str | None) -> str | None:
    """Why the reverse-loop override cannot apply to this arm's frozen config."""
    if mode is None and observed_input is None:
        return None
    from spectramr.infrastructure.validation.reverse_override import reverse_override_defects

    try:
        settings, _ = regrade_settings(checkpoint)
    except (OSError, ValueError) as exc:
        return f"the frozen settings cannot be rebuilt to check the override: {exc}"
    defects = reverse_override_defects(settings, mode, observed_input)
    return defects[0] if defects else None


def _override_defect(checkpoint: Path, overrides: list[str]) -> str | None:
    """Why the ``-O`` list cannot apply to this arm's frozen settings."""
    if not overrides:
        return None
    from spectramr.config.overrides import apply_overrides

    try:
        apply_overrides(regrade_settings(checkpoint)[0], overrides)
    except (OSError, ValueError) as exc:
        return f"-O: {exc}"
    return None


_NEVER_FINISHED = ("pending", "failed", "cancelled", "timeout", "conversion_pending")


def summary_reports_finished(summary: object) -> bool:
    """Whether a parsed ``run_summary.json`` reports success without a wall-clock yield."""
    return (
        isinstance(summary, dict)
        and summary.get("success") is True
        and not summary.get("wall_clock_yield")
    )


def _unfinished(status: str, run_dir: Path) -> str | None:
    """Why the arm cannot be graded yet, or ``None``.

    ``campaign_state.json`` is only refreshed by ``campaign status``, so an arm that finished since
    the submit still reads ``submitted``/``running``; the run's own ``run_summary.json`` is the
    evidence that decides those two.
    """
    if status in _NEVER_FINISHED:
        return f"arm status is {status!r}, not completed"
    if status == "completed":
        return None
    try:
        summary = json.loads((run_dir / "run_summary.json").read_text())
    except (OSError, ValueError):
        return (
            f"arm status is {status!r} and {run_dir.name}/run_summary.json is missing or unreadable"
        )
    if summary_reports_finished(summary):
        return None
    return f"arm status is {status!r} and its run_summary.json does not report a finished run"
