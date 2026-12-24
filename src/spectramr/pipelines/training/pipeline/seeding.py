"""The run's two `seed_libraries` calls: the first before anything is built, the data-rank reseed after."""

import logging
import time
from datetime import datetime

from spectramr.accelerator import (
    apply_enable_cudnn,
    resolved_enable_cudnn,
    resolved_fp32_precision,
)
from spectramr.core.seed_libraries import seed_libraries
from spectramr.core.seeding import SeedPlan, install_plan
from spectramr.infrastructure.training.precision_reconciliation import apply_reconciled_precision
from spectramr.infrastructure.validation.config_health_checker import (
    FATAL_HEALTH_CHECKS,
    validate_config_health,
)
from spectramr.infrastructure.validation.strict_audit import strict_audit_refusal
from spectramr.pipelines.parallel import resolve_data_rank
from spectramr.pipelines.training.pipeline.state import Halt, PipelineRun

logger = logging.getLogger(__name__)


def seed_and_check_health(run: PipelineRun) -> Halt | None:
    config = run.config
    # 0. Global Seeding. The SeedPlan is the one seed source; `training.seed` and the root
    # `seed:` rename into `run.seed`, which only the plan reads (schemas/renames.py).
    # No rank offset HERE, on purpose. This runs before the model is built
    # (stage 3), and identical weights across ranks is a correctness requirement,
    # not a nicety: FSDP shards from rank 0's parameters and DDP's initial
    # broadcast is skippable, while strategy-owned auxiliary modules built at
    # stage 7 are never broadcast at all. The per-rank data stream is seeded
    # separately once construction is finished — see the second call below.
    # Here, not only in initialize_accelerator: ablation, hpo and fit enter without it.
    apply_enable_cudnn(resolved_enable_cudnn(config))
    plan = SeedPlan.from_settings(config)
    install_plan(plan)
    seed = plan.master
    seed_libraries(plan, "init", **resolved_fp32_precision(config))
    # Before any dataset exists: the data layer reads the compute precision this declares.
    apply_reconciled_precision(config)
    # Wall-clock anchors for the run summary (duration + throughput). Cheap
    # stdlib calls; never gated on anything that can fail.
    run_started_at = datetime.now().astimezone()
    run_start_perf = time.perf_counter()
    try:
        from spectramr.infrastructure.logging import banner as _banner

        _banner(
            f"Training pipeline · seed={seed}",
            logger=logger,
        )
    except Exception:  # pragma: no cover - logging never blocks training
        logger.info(f"[Pipeline] Global seed set to {seed} (Deterministic Mode Enabled)")

    # Run identity, emitted HERE and not with the provenance banner below.
    # `build_container` (a few lines down) runs LoggingService.setup, which
    # pushes `logging.sinks.level` onto the root logger, every existing logger
    # and every handler — so on an arm setting `level: warning` this is the last
    # point at which an INFO line reaches the console at all. What parallelism a
    # run got is not per-step narration that a quiet run is entitled to drop.
    from spectramr.infrastructure.logging.provenance import log_startup_summary

    log_startup_summary(config, logger=logger)

    # 1. Build Container & Resolve Services
    # (dict configs were already normalized to TrainingSettings at function top.)

    # 1.5 Workflow maturity gate — a STUB regime cannot run any pipeline and an
    # EVAL_ONLY regime cannot be trained. Raises WorkflowNotImplementedError
    # (no-op when the arm declares no workflow: block).
    from spectramr.domain.workflows import enforce_pipeline_maturity_for_config

    enforce_pipeline_maturity_for_config(config, "train")

    # 1a. Run Configuration Health Check (FAIL-FAST on the checks that make a run
    # impossible). Those abort before the model + data pipeline are instantiated;
    # every other error falls through with a warning so that configs with
    # non-fatal issues still run.
    #
    # Which checks are terminal is the CHECKER's knowledge, not the pipeline's —
    # it lives in FATAL_HEALTH_CHECKS beside the checks themselves.
    health_report = validate_config_health(config)
    fatal_errors = [r for r in health_report.errors if r.check_name in FATAL_HEALTH_CHECKS]
    if fatal_errors:
        error_msgs = "; ".join(r.message for r in fatal_errors)
        # The fix hint is what makes the abort actionable (e.g. the exact
        # ``pip install`` line), and a cluster user reads the returned error, not
        # only the log — so carry it into both.
        hints = " ".join(f"fix: {r.fix_hint}" for r in fatal_errors if r.fix_hint)
        checks = ", ".join(sorted({r.check_name for r in fatal_errors}))
        logger.error(
            "[Pipeline] FATAL: pre-flight check failed (%s): %s %s",
            checks,
            error_msgs,
            hints,
        )
        return Halt(
            {
                "error": f"[{checks} Pre-Flight] {error_msgs} {hints}".strip(),
                "success": False,
            }
        )
    if not health_report.passed:
        logger.warning("[Pipeline] WARNING: Config health check found non-fatal errors (see logs)")

    # 1b. An arm that opts in (audit.enforce_at_train) trains only on a config the
    # strict audit accepts: the same report and verdict as `spectramr audit --strict`.
    refusal = strict_audit_refusal(config, health_report=health_report)
    if refusal is not None:
        logger.error("[Pipeline] FATAL: %s", refusal)
        return Halt({"error": f"[strict audit] {refusal}", "success": False})
    run.health_report = health_report
    run.run_start_perf = run_start_perf
    run.run_started_at = run_started_at


def reseed_data_stream(run: PipelineRun) -> None:
    config = run.config
    # 7. Strategy setup

    # 8. TensorBoard is constructed AFTER resume — see below. It needs
    # `start_iteration` for `purge_step`, and building it here would mean a
    # resumed run keeps the pre-crash event tail.

    # 8b. Per-rank data-stream seeding (issue #1124).
    #
    # The second `seed_libraries` call of the run, and the reason two `[Accelerator]`
    # lines appear in the log. Stage 0 seeded every rank identically so weight
    # init would agree; from here on the ranks must DISAGREE, or all N processes
    # draw the same random augmentations and patch crops and the effective
    # augmentation diversity of the run is 1/N. `DistributedSampler` is unaffected
    # either way — it partitions by rank without consulting the RNG — so this is
    # about transform randomness, not which samples a rank sees.
    #
    # Placement is pinned on both sides. It must land AFTER stage 7, so every
    # module (generator, discriminator, strategy-owned heads) is already built
    # from the shared seed; and BEFORE stage 9, because checkpoint resume restores
    # the saved RNG state (`core/rng_state.py`, applied by
    # `checkpointing.resume` on rank 0) and a re-seed after that would
    # throw the resumed stream away. Rank 0 only: the checkpoint carries one
    # process's streams, so the offset below is what keeps the other ranks
    # drawing different augmentations after a resume.
    #
    # The sharded train queue starts its first subject pass lazily, after this
    # reseed, so that pass and its worker augmentation draws are rank-offset too.
    # Plain loaders' workers derive from `torch.initial_seed()`, also rank-offset.
    # Same determinism and fp32 policy as stage 0 so the backend flags cannot flap.
    #
    # Guarded on rank != 0 so this is a NO-OP for every single-process run: rank 0
    # and non-distributed runs keep their current stream (continuing from whatever
    # construction consumed) and their results do not move, while only the ranks
    # that were duplicating rank 0 change. The resulting asymmetry — rank 0's
    # stream continues, ranks >0 restart at `seed + rank` — is intended. All that
    # is required is that the N streams differ; making it unconditional would buy
    # symmetry at the cost of shifting every existing single-GPU baseline.
    _data_rank = resolve_data_rank(config)
    plan = SeedPlan.from_settings(config, _data_rank)
    install_plan(plan)
    if _data_rank:
        seed_libraries(plan, "data", **resolved_fp32_precision(config))
