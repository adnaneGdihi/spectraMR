"""Phase 2: build the DI container, resolve its services, and open the run's provenance record."""

import logging
from typing import Any

from spectramr import bootstrap
from spectramr.core.seeding import run_seed
from spectramr.domain.interfaces.service_interfaces import (
    ICheckpointService,
    ILoggingService,
    IMetricsService,
)
from spectramr.infrastructure.logging.sinks import resolve_run_dir
from spectramr.pipelines.training.pipeline.state import PipelineRun

logger = logging.getLogger(__name__)


def bootstrap_run(run: PipelineRun) -> None:
    config = run.config
    device = run.device
    health_report = run.health_report
    is_sanity_check = run.is_sanity_check
    run_started_at = run.run_started_at
    validate_only = run.validate_only
    validate_only_declared = run.validate_only_declared
    # Bootstrap Services
    container = bootstrap.build_container(
        config,
        device=device,
        run_dir=resolve_run_dir(config, is_sanity_check),
        health_report=health_report,
    )

    logging_service = container.resolve(ILoggingService)
    checkpoint_service = container.resolve(ICheckpointService)
    metrics_service = container.resolve(IMetricsService)

    # Log startup
    run_name = "unnamed_run"
    if config.logging.identity.run:
        run_name = config.logging.identity.run
    elif config.metadata:
        run_name = config.metadata.name or "unnamed_run"

    logging_service.log_info(f"Training run initialized: {run_name}")

    # Capture run provenance (git/env/host/config-hash/effective-batch) up
    # front so even a build-time crash leaves a forensic trace. Model + data
    # sizes are filled in once the environment is built (below). Fail-open:
    # provenance must never block training.
    provenance: dict[str, Any] = {}
    try:
        from spectramr.infrastructure.logging.provenance import collect_run_provenance

        provenance = collect_run_provenance(
            config,
            seed=run_seed(),
            device=device,
            run_name=run_name,
            started_at=run_started_at,
        )
    except Exception:  # pragma: no cover - provenance never blocks training
        logger.debug("run provenance capture failed", exc_info=True)
    provenance["validate_only"] = {
        "applied": validate_only,
        "declared": "training.validate_only" if validate_only_declared else None,
    }

    # Publish that identity so every debug snapshot this process writes carries
    # it (#1299). The record is HANDED OVER rather than rebuilt downstream: a
    # snapshot that minted its own id would differ from `provenance.json`'s by
    # its timestamp alone, and one run with two identities is worse than one
    # with none. Fail-open like everything else on this path -- a snapshot with
    # a fallback identity still says which run it is not from.
    try:
        from spectramr.infrastructure.training.snapshot_provenance import (
            set_run_identity,
        )

        set_run_identity(provenance)
    except Exception:  # pragma: no cover - identity never blocks training
        logger.debug("run identity publication failed", exc_info=True)

    # Per-rank device inventory. `all_gather_object` is a COLLECTIVE, so its
    # placement is load-bearing rather than stylistic: it sits here, before the
    # pipeline build, because every later provenance site is inside `if
    # provenance:` *and* inside the build's `try:` -- and both of those guards
    # are rank-divergent. `collect_run_provenance` fail-opens per rank, so
    # `provenance` can be `{}` on one rank and populated on another; a build
    # failure returns early on one rank only. Either asymmetry strands the
    # remaining ranks at the collective forever. Here the only guard is
    # `is_initialized()`, inside the helper, which is uniform by construction.
    #
    # Note this is also why the gather is NOT rank-gated even though the *write*
    # below is: gating a collective on rank 0 is a guaranteed hang.
    try:
        from spectramr.infrastructure.logging.provenance import rank_device_inventory

        _rank_devices = rank_device_inventory()
        if _rank_devices and provenance:
            provenance["rank_devices"] = _rank_devices
    except Exception:  # pragma: no cover - provenance never blocks training
        logger.debug("per-rank device inventory failed", exc_info=True)

    # Where this run's log actually went. `logging.sinks.dir` is authoritative
    # over the run directory -- correct per non-negotiable 3b, since a declared
    # value must not be replaced by a caller default -- so the log routinely
    # lands somewhere other than beside the artifacts it describes, and nothing
    # recorded which path won. A run could therefore ship provenance, a resolved
    # config, TensorBoard events, debug snapshots and PNGs while its log was
    # unfindable from any of them. `relocated_from` is populated only when the
    # declared directory was unwritable and the whole log was moved to a temp
    # dir, which is wiped at compute-node teardown: recorded rather than
    # silently omitted, so the absence is attributable after the fact.
    try:
        if provenance:
            _log_record: dict[str, Any] = {
                "resolved_path": getattr(logging_service, "resolved_log_path", None),
                "declared_sinks_dir": config.logging.sinks.dir,
            }
            # Who decided the level (cli / env / config / default), not only the number.
            from spectramr.config.schemas.loss_logging import resolve_loss_row_every
            from spectramr.infrastructure.logging.log_policy import current_level, current_policy
            from spectramr.infrastructure.logging.progress import resolve_progress_mode

            _level = current_level()
            if _level is not None:
                _log_record["level"] = {"value": _level.name, "source": _level.source}
            # Who logs, to which stream, and how progress shows, as resolved for this run.
            _log_record["policy"] = {
                **current_policy(),
                "progress": resolve_progress_mode(config.logging),
            }
            _log_record["loss_csv_row_every"] = resolve_loss_row_every(
                config.loss_logging, config.logging.intervals.log
            )
            _log_record["sinks_dir_source"] = getattr(logging_service, "sinks_dir_source", None)
            _log_record["sinks"] = logging_service.sink_records()
            _relocated = getattr(logging_service, "log_dir_relocated_from", None)
            if _relocated:
                _log_record["relocated_from"] = _relocated
                _log_record["incomplete"] = [
                    "the declared log directory was not writable; the log was "
                    "moved to a temporary directory that a compute node wipes "
                    "at job teardown"
                ]
            provenance["logging"] = _log_record
    except Exception:  # pragma: no cover - provenance never blocks training
        logger.debug("log destination provenance failed", exc_info=True)
    run.checkpoint_service = checkpoint_service
    run.logging_service = logging_service
    run.metrics_service = metrics_service
    run.provenance = provenance
