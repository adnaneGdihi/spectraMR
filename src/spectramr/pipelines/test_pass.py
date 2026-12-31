"""The held-out test pass: one scored sweep of ``data.source.test_index_path`` after training.

It runs on the weights the run ends with (the best ones under ``restore_best_weights``) and
writes ``final_eval.json`` -- ``{metric: {case_id: value}}``, the file the report reads as the
``test`` split -- plus ``test_metrics.json`` stating what was scored. Nothing here feeds
checkpoint selection or early stopping.
"""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from spectramr.core.run_artifacts import FINAL_EVAL_JSON, SAMPLER_SWEEP_JSON, TEST_SUBDIR
from spectramr.core.seeding import run_seed
from spectramr.core.topology import resolve_world_size
from spectramr.data.index.paired_partition import declares_twin_heldout
from spectramr.data.plane.writers.kspace_export import KSPACE_EXPORT_SUBDIR, KSpaceVolumeExporter
from spectramr.data.plane.writers.session_export import SESSION_OUTPUTS_SUBDIR, SessionOutputWriter
from spectramr.infrastructure.builders.directors.test_split import (
    declares_test_set,
    measured_test_sessions,
)
from spectramr.infrastructure.reporting.test_split.degradation_guard import DegradationGuard
from spectramr.infrastructure.reporting.test_split.slice_writer import (
    SLICES_SUBDIR,
    HeldOutSliceWriter,
)
from spectramr.infrastructure.reporting.test_split.variance_writer import attach_variance_writer
from spectramr.infrastructure.training.strategies.mixins.validation_targets import (
    scores_every_other_repetition,
)
from spectramr.pipelines.sampler_sweep_pass import run_sampler_sweep
from spectramr.pipelines.test_pass_rows import _bare, final_eval_from_rows
from spectramr.pipelines.test_pass_saliency import (
    _line_saliency_recorder,
    _write_line_saliency,
)

logger = logging.getLogger(__name__)

TEST_SUMMARY_JSON = "test_metrics.json"

def run_test_pass(
    loop: Any,
    pipeline: Any,
    strategy: Any,
    config: Any,
    run_dir: Path,
    *,
    iteration: int,
    weights: str,
    weights_iteration: int | None = None,
    write: bool = True,
) -> dict[str, Any] | None:
    """Score the held-out test set once; ``None`` when the arm declares none.

    Every data-parallel rank scores the whole test set, so rank 0's per-case rows and
    ``final_eval.json`` cover all of it. ``weights`` says which weights were scored ("best", "final", or the checkpoint a validate-only
    run loaded). Per-case rows need ``validation.per_batch_rows``; without them ``final_eval.json`` holds
    the pass means as scalars, which the report reads the same way but cannot pair.
    """
    # refuse_kspace_export_at_launch owns every refusal; the run never reaches here otherwise.
    export = _exports_kspace(config)
    if not declares_test_set(config):
        return None
    out_dir = Path(run_dir) / TEST_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    # Beside its own training CSV name, so the pass writes `test/validation_*.csv`, not the run's.
    csv_file = out_dir / "training_metrics.csv"
    for stale in ("validation_batches.csv", "validation_metrics.csv"):  # appended to, not replaced
        (out_dir / stale).unlink(missing_ok=True)
    if write:  # a rerun without a sweep must not leave an older one beside this pass
        (Path(run_dir) / SAMPLER_SWEEP_JSON).unlink(missing_ok=True)

    loaders = pipeline.data_loaders
    # Built with the environment (fail-fast on a missing manifest, sampler-wrapped under DDP).
    if loaders.get("test") is None:
        raise ValueError(
            "data.source.test_index_path is declared but the environment holds no test loader."
        )
    # Every slice this rank scores is rendered; the guard reads the first batch.
    writer = None
    if write:
        shutil.rmtree(out_dir / SLICES_SUBDIR, ignore_errors=True)
        writer = HeldOutSliceWriter(out_dir / SLICES_SUBDIR, DegradationGuard.from_config(config))
    strategy._test_slice_writer = writer
    exporter = None
    if export:
        shutil.rmtree(out_dir / KSPACE_EXPORT_SUBDIR, ignore_errors=True)
        exporter = KSpaceVolumeExporter(out_dir / KSPACE_EXPORT_SUBDIR, _export_provenance(config))
        strategy._test_kspace_exporter = exporter
    variance_writer = attach_variance_writer(config, strategy, out_dir) if write else None
    session = None
    if write and getattr(strategy, "exports_session_outputs", False):
        shutil.rmtree(out_dir / SESSION_OUTPUTS_SUBDIR, ignore_errors=True)
        stamp = {
            "model_type": config.model.model_type,
            "weights": weights,
            "iteration": int(iteration),
            "seed": int(run_seed()),
        }
        session = SessionOutputWriter(out_dir / SESSION_OUTPUTS_SUBDIR, stamp)
        strategy._test_session_writer = session
    saliency = _line_saliency_recorder(config, strategy)
    if saliency is not None:
        saliency.bind(strategy)
    try:
        with report_sinks_detached(strategy):
            metrics = loop.evaluate(iteration=iteration, epoch=0, csv_file=csv_file, split="test")
    finally:
        strategy._test_slice_writer = None
        strategy._test_variance_writer = None
        strategy._test_session_writer = None
        if saliency is not None:
            saliency.unbind(strategy)
        if exporter is not None:
            strategy._test_kspace_exporter = None

    def sweep() -> None:
        # After the headline result is on disk, so a failing or cut-off grid cannot lose it.
        with report_sinks_detached(strategy):
            run_sampler_sweep(
                loop, strategy, config, Path(run_dir), out_dir, iteration=iteration,
                weights=weights, weights_iteration=weights_iteration, write=write,
            )  # fmt: skip

    if writer is not None and writer.poisoned is not None:
        raise ValueError(f"[Test] refusing to report the test pass: {writer.poisoned}.")

    exported = exporter.finish() if exporter is not None else None
    if not write:
        sweep()
        return {"metrics": {k: float(v) for k, v in metrics.items()}}
    rows_csv = out_dir / "validation_batches.csv"
    per_case = final_eval_from_rows(rows_csv) if rows_csv.is_file() else {}
    payload: dict[str, Any] = per_case or {_bare(k): float(v) for k, v in metrics.items()}
    (Path(run_dir) / FINAL_EVAL_JSON).write_text(json.dumps(payload, indent=2, sort_keys=True))
    n_cases = max((len(v) for v in per_case.values() if isinstance(v, dict)), default=0)
    summary = {
        "split": "test",
        "manifest": _test_set_name(config),
        "n_cases": n_cases,
        "per_case": bool(per_case),
        "iteration": int(iteration),
        "weights": weights,
        # The step whose weights were scored: `iteration` is where the loop stopped,
        # which is not the restored best checkpoint (84001 vs 54000 on one arm).
        "weights_iteration": None if weights_iteration is None else int(weights_iteration),
        "metrics": {k: float(v) for k, v in metrics.items()},
    }
    if variance_writer is not None and variance_writer.paths:
        summary["variance_maps"] = {
            "dir": str(variance_writer.out_dir),
            "n": len(variance_writer.paths),
            "estimator": "population variance over ensemble_samples (Welford)",
        }
    if session is not None and session.paths:
        summary["session_outputs"] = {"dir": str(session.out_dir), "n": len(session.paths)}
    saliency_error = None
    if saliency is not None:
        summary["kspace_line_saliency"], saliency_error = _write_line_saliency(
            saliency, out_dir, strategy
        )
    if exported is not None:
        summary["kspace_export"] = {
            "dir": str(out_dir / KSPACE_EXPORT_SUBDIR),
            "rungs": exported["rungs"],
            "bytes_written": exported["bytes_written"],
            "bytes_on_disk": exported["bytes_on_disk"],
            "applied": exported["applied"],
            **_export_provenance(config),
        }
    (Path(run_dir) / TEST_SUMMARY_JSON).write_text(json.dumps(summary, indent=2))
    if writer is not None:
        writer.write_index()
        if not writer.rows:
            logger.info(
                "[Test] %s does not feed the slice writer from its validation_step; no test "
                "slice was rendered.",
                type(strategy).__name__,
            )
        # Imported here: every launch imports this module, and the report needs pandas and pyplot.
        from spectramr.infrastructure.reporting.test_split.report import write_test_outputs

        write_test_outputs(out_dir)
    logger.info(
        "[Test] %d cases from %s scored on the %s weights", n_cases, summary["manifest"], weights
    )
    sweep()
    if saliency_error is not None:
        # Recorded, not raised: a raise here would fail a run whose test result is already written.
        logger.error("[Test] k-space line saliency refused: %s", saliency_error)
    return summary


@contextlib.contextmanager
def report_sinks_detached(strategy: Any, *also: str) -> Iterator[None]:
    """The report's case sinks and the snapshot session are fed by the validation loop; a test
    pass must not add to them (a test batch would be written as a ``val`` snapshot). ``also``
    names further sinks of the caller's pass."""
    keys = ("_per_case_metric_sink", "_report_case_recorder", "snapshot_session", *also)
    sinks = {k: getattr(strategy, k, None) for k in keys}
    for key, sink in sinks.items():
        if sink is not None:
            setattr(strategy, key, None)
    try:
        yield
    finally:
        for key, sink in sinks.items():
            if sink is not None:
                setattr(strategy, key, sink)


def _test_set_name(config: Any) -> str:
    """How ``test_metrics.json`` names what was scored."""
    if measured := measured_test_sessions(config):
        return f"measured sessions {measured}"
    if declares_twin_heldout(config.data):
        return "SIMULATED held-out patients of data.scanner_twin"
    source = config.data.source
    return str(
        source.test_index_path or f"{source.paired_manifest_path} (config-owned test partition)"
    )


def _exports_kspace(config: Any) -> bool:
    validation = getattr(config, "validation", None)
    return validation is not None and validation.export_kspace is True


def refuse_kspace_export_at_launch(
    config: Any, strategy: Any, *, is_sanity_check: bool, validate_only: bool
) -> None:
    """Refuse ``validation.export_kspace`` before training wherever the test pass will not export.

    Called once by the training pipeline, right after the strategy is built and before the
    first step. The capability facts belong to the strategy's ``kspace_export_blocker``.
    """
    if not _exports_kspace(config):
        return
    if is_sanity_check:
        reason = "a sanity-check run skips the held-out test pass"
    elif not declares_test_set(config):
        reason = "the arm declares no held-out test set (data.source.test_index_path)"
    elif config.data.source.test_pass == "infer" and not validate_only:
        reason = (
            "data.source.test_pass=infer scores the test set only under `spectramr infer "
            "--test-split`; pass the knob there with -O"
        )
    elif resolve_world_size()[0] > 1:
        reason = (
            "a sharded test pass splits a volume's slices across ranks; launch with "
            "nproc_per_node=1"
        )
    else:
        blocker = getattr(strategy, "kspace_export_blocker", None)
        reason = (
            blocker() if callable(blocker) else f"{type(strategy).__name__} scores no k-space rungs"
        )
    if reason:
        raise ValueError(f"validation.export_kspace: {reason}.")



def _export_provenance(config: Any) -> dict[str, Any]:
    """What the exported tensors are, stamped in the manifest, each file and test_metrics.json."""
    data = config.data
    pooled = scores_every_other_repetition(config)
    return {
        "export_kspace": True,
        "reference": "batch target (repetition 1); every reference metric is the mean over "
        "target and target_alt (val_target_mode all_other_reps), per-target columns _tgt1/_tgt2"
        if pooled
        else "batch target scored by every image metric (data.target_mode), "
        "not heldout_a/heldout_b",
        "target_mode": str(getattr(data.target_mode, "value", data.target_mode)),
        "coil_whitening_declared": bool(data.coils.whitening.enabled),
        "grid": "model k-space grid, before any metric crop",
        "dtype": "complex64",
    }


__all__ = [
    "refuse_kspace_export_at_launch",
    "report_sinks_detached",
    "run_test_pass",
]
