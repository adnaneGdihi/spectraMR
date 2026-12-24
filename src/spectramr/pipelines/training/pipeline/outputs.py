"""Phase 6: the run directory, its output folders, and the provenance and resolved-config artifacts."""

import json
import logging

from spectramr.core.wall_clock import resolve_yield_marker_path
from spectramr.infrastructure.checkpointing.layout import CheckpointLayout
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.logging.sinks import resolve_run_dir
from spectramr.infrastructure.validation.resolved_config_writer import (
    write_ledger_failure_sentinel,
    write_resolved_config,
)
from spectramr.pipelines.training.pipeline.run_summary import _retire_previous_summary
from spectramr.pipelines.training.pipeline.state import PipelineRun

logger = logging.getLogger(__name__)


def _write_provenance(run: PipelineRun) -> None:
    text = json.dumps(run.provenance, indent=2, default=str)
    for path in run.provenance_files:
        path.write_text(text)


def close_staging(run: PipelineRun) -> None:
    """Stop the copies made while the run read, and write what they did into its provenance."""
    from spectramr.data.staging import close_background

    done = close_background()
    if done is None or not run.provenance or "data_staging" not in run.provenance:
        return
    run.provenance["data_staging"]["background"] = done
    try:
        _write_provenance(run)
    except OSError as e:
        logger.warning("Failed to stamp the staging record into the provenance: %s", e)


def prepare_outputs(run: PipelineRun) -> None:
    _is_rank_zero = run._is_rank_zero
    _resolved_rank = run._resolved_rank
    config = run.config
    health_report = run.health_report
    is_sanity_check = run.is_sanity_check
    logging_service = run.logging_service
    pipeline = run.pipeline
    provenance = run.provenance
    run_started_at = run.run_started_at
    run_dir = resolve_run_dir(config, is_sanity_check)
    output_dir = str(run_dir)
    if is_sanity_check:
        logging_service.log_info(f"🧪 SANITY CHECK MODE: Redirecting outputs to {output_dir}")

    # Construct paths map for local usage
    # Write directly to output_dir, not nested under run_name
    paths = {
        "run_output_dir": str(run_dir),
        "csv_log_file": str(run_dir / "logs" / "training_metrics.csv"),
        "log_dir": str(run_dir / "logs"),
    }

    # Clear any yield marker from the PREVIOUS link of this chain before the
    # run starts. A stale marker requeues a run that has already finished.
    try:
        resolve_yield_marker_path(run_dir).unlink(missing_ok=True)
    except OSError:  # pragma: no cover - a read-only dir fails louder below
        logger.debug("could not clear the wall-clock yield marker", exc_info=True)

    if _is_rank_zero:
        _retire_previous_summary(run_dir, started_at=run_started_at)

    # Ensure output directories exist
    try:
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
        CheckpointLayout.for_run(run_dir).ensure()
        logging_service.log_info(f"Output directories created at: {run_dir}")
    except Exception as e:
        logging_service.log_warning(f"Failed to create output dirs at {run_dir}: {e}")

    # The held-out test set (named or config-owned) is recorded on the first run, verified after;
    # split_sites.json beside it is a hard write, read by HPO's test-site leak check.
    if not is_sanity_check and RankUtility.is_main_rank():
        from spectramr.data.index.split_sites_record import write_declared_split_sites
        from spectramr.data.index.test_split_record import (
            derived_test_split_record,
            write_or_verify_test_split,
        )

        data_split = getattr(pipeline, "data_split", None)
        write_or_verify_test_split(run_dir, derived_test_split_record(config.data, data_split))
        write_declared_split_sites(run_dir, config.data.split.test_sites, data_split)

    # Persist the run's provenance + the *resolved* config (post-defaults /
    # post-migration SSOT) as self-describing artifacts, so a bundle can be
    # traced back to its commit/host/knobs without re-parsing the source YAML.
    # Both soft-fail — a stamp hiccup must never break a real training run.
    #
    # `resolved_config.json` carries the run's FINAL state; it has never carried
    # the DELTA from what the YAML declared. The `_ledger` block adds that: every
    # key the schema dropped, defaulted or rewrote, plus every kwarg a consumer
    # could not accept. It is an additive top-level key, deliberately not an
    # inline per-key annotation, so existing readers keep working unchanged —
    # `infrastructure/reporting/cohort_ablation.py::_read_resolved_config` pulls
    # `metadata.tags.*` as raw scalars.
    # `run_dir` is rank-INVARIANT: it comes from `config.training.output_dir`
    # on a frozen config, not from a per-rank timestamp. So under DDP every rank
    # wrote the same two paths and the artifact was last-writer-wins -- which
    # looks fine (the file exists, the JSON is valid) while being an arbitrary
    # rank's view. Rank 0's record is the canonical one; the others land beside
    # it under their own names, because they are the only place the per-rank
    # `local_rank`/`device` facts survive and discarding them would make the new
    # inventory unverifiable.
    _provenance_name = (
        "provenance.json" if _is_rank_zero else f"provenance_rank{_resolved_rank}.json"
    )
    try:
        if provenance:
            run.provenance_files.append(run_dir / _provenance_name)
            _write_provenance(run)
            # ...and again under the run's own id. The canonical name keeps
            # working for every existing reader, but it is overwrite-on-launch,
            # so relaunching an arm into the same directory destroys the record
            # of the previous run -- which is how `experiment_11_attention_none`
            # ended up with five launches' artifacts in one directory and no way
            # to tell which config produced the `step_004000` snapshots (#1299).
            # Additive, not a rename: a copy costs a few KB and cannot break a
            # reader, whereas moving the canonical file would.
            #
            # Rank-differentiated for the SAME reason the canonical name above
            # is. `run_dir` is rank-invariant, so an ungated write here has two
            # failure modes and no good one. When ranks agree on `run_id` every
            # rank writes one path and it is last-writer-wins -- an arbitrary
            # rank's view under a name that reads as the run's own record, which
            # is exactly what the block above exists to stop. When they do NOT
            # agree it is worse: `run_id` is `<slug>-<YYYYmmdd_HHMMSS>-<sha>`
            # built from each rank's own `datetime.now()`, and
            # `collect_run_provenance` fail-opens per rank, so two ranks whose
            # calls straddle a second boundary mint different ids and one run
            # scatters N files each claiming to be its record. That is the "one
            # run, two identities" outcome snapshot_provenance calls worse than
            # none.
            _run_id = provenance.get("run_id")
            if _run_id:
                _id_name = (
                    f"provenance_run_{_run_id}.json"
                    if _is_rank_zero
                    else f"provenance_run_{_run_id}_rank{_resolved_rank}.json"
                )
                run.provenance_files.append(run_dir / _id_name)
                _write_provenance(run)
        if hasattr(config, "model_dump") and _is_rank_zero:
            # The artifact's shape is owned by the audit layer, not by this
            # pipeline: it answers an audit question, and two surfaces
            # hand-rolling the same JSON is how the two disjoint validation
            # stacks happened.
            write_resolved_config(
                run_dir,
                config,
                run_id=provenance.get("run_id") if provenance else None,
                health_report=health_report,
                ledger_source="run_training_pipeline",
            )
    except Exception as e:
        logging_service.log_warning(f"Failed to stamp provenance/resolved config: {e}")
        # A ledger that silently fails to record is the very failure class it
        # exists to detect, so the failure becomes a disk artifact rather than a
        # log line that scrolls off a SLURM buffer.
        write_ledger_failure_sentinel(run_dir, e)
    run.output_dir = output_dir
    run.paths = paths
    run.run_dir = run_dir
