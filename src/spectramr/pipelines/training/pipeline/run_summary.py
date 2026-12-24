"""The run summary and the failure record: `run_summary.json` and its precursors."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from spectramr.infrastructure.checkpointing.layout import CheckpointLayout

logger = logging.getLogger(__name__)


def _checkpoint_summary(run_dir: Path) -> dict[str, Any]:
    """Where the checkpoints went, and what is there at the end of the run (#503).

    The directory is the one every training-loop save writes,
    ``<run_dir>/checkpoints``; no config key moves it (#1972, #2842).

    exp_vf_01 retrieved a present-but-empty ``checkpoints/`` while its log named
    files it had written; listing what is actually there lets the bundle say
    whether anything was saved.

    Never raises: this is a diagnostic in a footer, and a stat() failure on a
    network filesystem must not cost the run its summary.
    """
    out: dict[str, Any] = {"dir": None, "files": [], "total_bytes": 0}
    try:
        layout = CheckpointLayout.for_run(run_dir.expanduser().resolve())
        out["dir"] = str(layout.directory)
        entries = sorted(layout.entries(), key=lambda e: e.path.name)
        out["files"] = [{"name": e.path.name, "bytes": e.path.stat().st_size} for e in entries]
        out["total_bytes"] = sum(f["bytes"] for f in out["files"])
    except Exception:
        pass
    return out


def _retire_previous_summary(run_dir: Path, *, started_at: datetime | None) -> None:
    """Mark an earlier run's ``success: true`` unknown once a new run starts in ``run_dir``.

    A hard kill writes no summary, so the previous link's green flag would otherwise
    stand for the run that died.
    """
    path = run_dir / "run_summary.json"
    try:
        summary = json.loads(path.read_text())
    except (OSError, ValueError):
        return
    if not isinstance(summary, dict) or summary.get("success") is not True:
        return
    summary["success"] = None
    summary["superseded_by_run_started_at"] = started_at.isoformat() if started_at else None
    try:
        path.write_text(json.dumps(summary, indent=2, default=str))
    except OSError as exc:
        logger.warning("could not retire the previous run summary at %s (%s)", path, exc)


def _record_failed_run(
    config: Any,
    result: dict[str, Any],
    *,
    run_dir: Path,
    write: bool,
    seed: int | None,
    provenance: dict[str, Any] | None,
    started_at: datetime | None,
) -> dict[str, Any]:
    """Write a failed run's summary over any previous run's, then return ``result``.

    Without this a crashed re-run left the last completed run's ``success: true``
    on disk, and triage read a dead arm as green (#182). ``write`` is the
    rank-zero gate: the summary path is rank-invariant.
    """
    if write:
        _emit_run_summary(
            config,
            run_dir=run_dir,
            result=result,
            seed=seed,
            logger_=logger,
            provenance=provenance,
            started_at=started_at,
        )
    return result


def _emit_run_summary(
    config: Any,
    *,
    run_dir: Path,
    result: dict[str, Any],
    seed: int | None,
    logger_: Any,
    provenance: dict[str, Any] | None = None,
    started_at: datetime | None = None,
) -> None:
    """Emit ``run_summary.json`` -- the run's self-describing footer.

    Stamps the run's primary knobs (seed, mode, strategy, output dir,
    success flag) plus any best-metric summary the training loop wrote
    into ``result``, and folds in the provenance record (run_id, git, host,
    config hash) + wall-clock timing so the footer alone answers "what ran,
    where, from which commit, and for how long". Soft-fails so a path / JSON-
    encoding hiccup never masks an otherwise-successful training run.

    Part of the Phase 4 logging-hygiene pass: every bundle becomes
    self-describing without having to re-parse the source YAML.
    """
    import json

    from spectramr.infrastructure.logging.provenance import (
        hardware_summary as _hardware_summary,
    )

    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        prov = provenance or {}
        if isinstance(prov.get("io_backend"), dict):
            from spectramr.infrastructure.logging.io_backend_provenance import stamp_degradation

            stamp_degradation(prov["io_backend"])
        summary = {
            "run_id": prov.get("run_id"),
            "run_name": prov.get("run_name")
            or config.logging.identity.run
            or (config.metadata.name if getattr(config, "metadata", None) else None),
            # The arm's declared author, beside the name the line above reads, so the
            # run record says who declared it (non-negotiable 8).
            "author": (
                getattr(config.metadata, "author", None)
                if getattr(config, "metadata", None)
                else None
            ),
            "seed": seed,
            "seeds": prov.get("seeds"),
            # Never defaulted (#181): an absent or non-boolean flag is unknown,
            # which is not success.
            "success": (
                result.get("success")
                if isinstance(result, dict) and isinstance(result.get("success"), bool)
                else None
            ),
            "strategy_class": (
                config.training.strategy_class if config.training is not None else None
            ),
            "model_type": config.model.model_type,
            "output_dir": str(run_dir),
            # --- timing -----------------------------------------------------
            "started_at": (started_at.isoformat(timespec="seconds") if started_at else None),
            "ended_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "duration": (result.get("training_time") if isinstance(result, dict) else None),
            "duration_sec": (result.get("duration_sec") if isinstance(result, dict) else None),
            "iterations_per_sec": (
                result.get("iterations_per_sec") if isinstance(result, dict) else None
            ),
            "train_iterations_per_sec": (
                result.get("train_iterations_per_sec") if isinstance(result, dict) else None
            ),
            # Whole-run share of wall time spent waiting for a batch: the answer to
            # "was the accelerator starved", with no profiler attached.
            "loader_wait": (result.get("loader_wait") if isinstance(result, dict) else None),
            # The feed depths that ran ({"train", "val"}): an unset knob resolves to 0 off CUDA.
            "device_feed": (result.get("device_feed") if isinstance(result, dict) else None),
            # Cores each task used per phase, and the core count the next run should request.
            "cpu_profile": (result.get("cpu_profile") if isinstance(result, dict) else None),
            "transform_chain": (
                result.get("transform_chain") if isinstance(result, dict) else None
            ),
            # Failed snapshot writes are logged, never raised; the count says the trace set is short.
            "snapshot_write_failures": (
                result.get("snapshot_write_failures") if isinstance(result, dict) else None
            ),
            # --- metrics ----------------------------------------------------
            "best_metrics": (result.get("best_metrics") if isinstance(result, dict) else None),
            # False when restore_best_weights was asked for and the restore failed:
            # the final checkpoint then holds the last weights, not the best.
            "best_weights_restored": (
                result.get("best_weights_restored") if isinstance(result, dict) else None
            ),
            "final_loss": (result.get("final_loss") if isinstance(result, dict) else None),
            "error": result.get("error") if isinstance(result, dict) else None,
            "error_type": result.get("error_type") if isinstance(result, dict) else None,
            "validation_events": (
                result.get("validation_events") if isinstance(result, dict) else None
            ),
            "validation_events_with_finite_metric": (
                result.get("validation_events_with_finite_metric")
                if isinstance(result, dict)
                else None
            ),
            # --- traceability (provenance subset) ---------------------------
            "config_sha256": prov.get("config_sha256"),
            "git": prov.get("git"),
            "host": (prov.get("env") or {}).get("hostname"),
            "effective_batch": (prov.get("batch") or {}).get("effective"),
            "model_params": (prov.get("model") or {}).get("total"),
            # GPU count/type + cores/RAM the run actually had. Without it the
            # ``iterations_per_sec`` above is not comparable across arms.
            "hardware": _hardware_summary(prov) or None,
            "slurm": prov.get("slurm") or None,
            "io_backend": prov.get("io_backend"),
            # Backend + resolved resources when started via ``spectramr launch``
            # (pitfall #15c); None for a plain ``spectramr train``.
            "launch": prov.get("launch") or None,
            # --- artifacts ---------------------------------------------------
            # #503: an empty `checkpoints/` in a retrieved bundle cannot say
            # whether anything was saved; the listing lets the bundle answer it.
            "checkpoints": _checkpoint_summary(run_dir),
        }
        ck = summary["checkpoints"]
        ckpt_cfg = getattr(config, "checkpoint", None)
        # A validate-only run grades weights it loaded and never saves any.
        if (
            ck.get("dir")
            and not ck.get("files")
            and getattr(ckpt_cfg, "enabled", False)
            and not (isinstance(result, dict) and result.get("validate_only"))
        ):
            logger_.warning(
                "Checkpointing is enabled and no checkpoint file is in %s at the "
                "end of the run (#503).",
                ck["dir"],
            )
        path = run_dir / "run_summary.json"
        path.write_text(json.dumps(summary, indent=2, default=str))
        logger_.info(
            "Wrote run summary → %s (run_id=%s, took %s)",
            path,
            summary.get("run_id"),
            summary.get("duration"),
        )
    except Exception as exc:
        logger_.warning("run-summary stamp failed (%s)", exc)
