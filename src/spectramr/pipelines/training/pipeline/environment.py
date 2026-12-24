"""Phases 3 and 4: build the training environment, then resolve rank identity and the stability manager."""

import logging

from spectramr.core.module_utils import unwrap_model
from spectramr.core.seeding import run_seed
from spectramr.infrastructure.logging.sinks import resolve_run_dir
from spectramr.infrastructure.training.builders.director import TrainingEnvironmentDirector
from spectramr.models.stability.manager import StabilityManager
from spectramr.pipelines.parallel import is_rank_zero, resolve_global_rank
from spectramr.pipelines.training.pipeline.resume_io import _resume_checkpoint_layout
from spectramr.pipelines.training.pipeline.run_summary import _record_failed_run
from spectramr.pipelines.training.pipeline.state import Halt, PipelineRun

logger = logging.getLogger(__name__)


def build_environment(run: PipelineRun) -> Halt | None:
    config = run.config
    env = run.env
    is_sanity_check = run.is_sanity_check
    logging_service = run.logging_service
    provenance = run.provenance
    resume_path = run.resume_path
    run_started_at = run.run_started_at
    validate_only = run.validate_only
    # 2. Initialize Helper Services (that aren't in DI yet or are local)

    # 3. Build the training environment (models, optimizers, losses, data, physics)
    # through TrainingEnvironmentDirector.
    checkpoint_layout: dict[str, bool] = {}
    try:
        if env is not None:
            # Scripting / in-process path: reuse a pre-built TrainingEnvironment
            # instead of running the config-driven director, then drive the SAME
            # loop below. (Container + services were already built above.)
            pipeline = env
        else:
            checkpoint_layout = _resume_checkpoint_layout(
                resume_path, resolve_run_dir(config, is_sanity_check), logging_service
            )
            director = TrainingEnvironmentDirector(config)
            pipeline = director.build_environment(
                with_test_loader=validate_only or config.data.source.test_pass == "train_end",
                checkpoint_layout=checkpoint_layout,
            )

        generator = pipeline.models.get("generator")
        optimizer_g = pipeline.optimizers.get("opt_g")

        logging_service.log_info(
            f"Training environment built: "
            f"generator={type(generator).__name__}, "
            f"optimizer_g={type(optimizer_g).__name__}, "
            f"train_loader with batch size {config.data.loader.batch_size}"
        )

        # Augment provenance with model + dataset sizes now that they exist,
        # then emit the human-scannable provenance banner. Fail-open.
        try:
            from spectramr.infrastructure.logging.provenance import (
                count_parameters,
                data_split_provenance,
                describe_dataloader,
                log_provenance,
                worker_provenance,
            )

            # The ``device`` stamped above is the REQUESTED one — the CLI's
            # ``--device``, which is None whenever the caller did not pass it.
            # The accelerated-run contract (non-negotiable 9b) wants the
            # RESOLVED device on the record, and only ``pipeline`` knows it.
            if provenance:
                resolved_device = getattr(pipeline, "device", None)
                if resolved_device is not None:
                    provenance["device"] = str(resolved_device)

                # Resolved parallelism, for the same reason as the device: the
                # config says what was ASKED for, only the runtime knows what
                # was BUILT. Every plugin computes this record during `adopt`
                # MERGE, do not replace: the plugin's record is thin, while
                # `parallel_provenance` already resolved rank, launcher, backend
                # and the DECLARED device/node counts. The plugin wins
                # collisions: where both speak, the runtime is the authority.
                parallel_runtime = getattr(pipeline, "parallel", None)
                if parallel_runtime is not None:
                    _plugin_record = dict(getattr(parallel_runtime, "provenance", None) or {}) or {
                        "strategy": getattr(parallel_runtime, "strategy", None)
                    }
                    provenance["parallel"] = {
                        **(provenance.get("parallel") or {}),
                        **_plugin_record,
                    }

                # Resolved compilation, for the same reason as the two above:
                # the config says compile.enabled, only the build knows WHERE
                # the wrap landed and whether it landed at all. `DDP(compile(m))`
                # and `compile(DDP(m))` produce identical YAML and different
                # runs.
                from spectramr.infrastructure.logging.provenance import (
                    compile_provenance,
                )

                provenance["compile"] = compile_provenance(
                    config, getattr(pipeline, "compile", None)
                )

                from spectramr.infrastructure.logging.provenance import (
                    initialization_provenance,
                )

                provenance["initialization"] = initialization_provenance(
                    config, getattr(pipeline, "initialization", None)
                )

                from spectramr.infrastructure.builders.warm_start import resolve_warm_start

                _warm = resolve_warm_start(config.model)
                if _warm.source is not None:
                    provenance["warm_start"] = _warm.as_provenance()

                from spectramr.infrastructure.logging.provenance import diagnostics_provenance

                provenance["diagnostics"] = diagnostics_provenance(config, generator)

            if provenance:
                # ``generator`` gates the PARAMETER COUNT only, so the in-process
                # ``env=`` entry above (no model built here) keeps its data counts
                # and banner.
                if generator is not None:
                    provenance["model"] = count_parameters(generator)
                    from spectramr.infrastructure.training.snapshot_provenance import (
                        forward_noise_scope,
                        mask_scope,
                    )

                    scope = mask_scope(config, generator)
                    if scope is not None:
                        provenance["mask_scope"] = scope
                    noise = forward_noise_scope(generator)
                    if noise is not None:
                        provenance["forward_noise"] = noise
                    mechanism = getattr(unwrap_model(generator), "provenance_record", None)
                    if callable(mechanism):
                        provenance["model_mechanism"] = mechanism()
                loaders = getattr(pipeline, "data_loaders", {}) or {}
                # ``is not None``, not truthiness: a DataLoader defines
                # ``__len__``, so an EMPTY loader is falsy and would be recorded
                # as ``None`` -- indistinguishable from "not built".
                # ``batches: 0`` is a finding; ``null`` is a shrug.
                provenance["data"] = {
                    split: describe_dataloader(loaders[split])
                    for split in ("train", "val", "test")
                    if loaders.get(split) is not None
                }
                _split = data_split_provenance(pipeline)
                if _split is not None:
                    provenance["data_split"] = _split
                    if "io_backend" in provenance:
                        from spectramr.infrastructure.logging.io_backend_provenance import (
                            stamp_plane_digest,
                        )

                        stamp_plane_digest(provenance["io_backend"], _split)
                _replaced = getattr(pipeline, "sampler_overrides", None)
                if _replaced:
                    provenance["train_sampler_overrides"] = _replaced
                _plan = getattr(pipeline, "patch_plan", None)
                if _plan is not None:
                    provenance["patch_plan"] = _plan.record()
                _workers = worker_provenance(getattr(pipeline, "data_workers", None))
                if _workers:
                    provenance["workers"] = _workers
                from spectramr.data.staging import staging_provenance

                provenance["data_staging"] = staging_provenance(config.data.staging)
                log_provenance(provenance, logger=logger)
        except Exception:  # pragma: no cover - provenance never blocks training
            logger.debug("run provenance banner failed", exc_info=True)
    except Exception as exc:
        logging_service.log_error(f"Training pipeline build failed: {exc}")
        logger.error("Training pipeline build failed", exc_info=True)
        # Emit whatever provenance we captured (git/env) so a build crash is
        # still traceable to a commit + host in the log.
        try:
            from spectramr.infrastructure.logging.provenance import log_provenance

            if provenance:
                log_provenance(provenance, logger=logger)
        except Exception:  # pragma: no cover
            pass
        return Halt(
            _record_failed_run(
                config,
                {
                    "error": f"Training pipeline build failed: {exc}",
                    "error_type": type(exc).__name__,
                    "success": False,
                },
                run_dir=resolve_run_dir(config, is_sanity_check),
                write=is_rank_zero(config),
                seed=run_seed(),
                provenance=provenance,
                started_at=run_started_at,
            )
        )

    # 4. Extract pipeline properties directly (no adapter wrapper)
    device_obj = pipeline.device
    logger.info(f"[Pipeline] Using device: {device_obj}")
    run.checkpoint_layout = checkpoint_layout
    run.generator = generator
    run.pipeline = pipeline


def resolve_identity(run: PipelineRun) -> None:
    config = run.config
    logging_service = run.logging_service
    # 5. Parallelism is applied by TrainingEnvironmentDirector at two ordered
    # hooks (Stage A before optimizers for FSDP, Stage B after for DP/DDP).
    _is_rank_zero = is_rank_zero(config)
    # Global rank, one file per process: ranks that share a data shard (tensor
    # peers) must still write distinct files. Resolved here, outside the `try:`
    # at the write site.
    _resolved_rank = resolve_global_rank(config)

    # 6. Stability Manager
    # Direct config access: the schema guarantees these fields, so no getattr defaults.

    gradient_clip_val = config.optimization.gradient.clip.value
    detect_anomalies = config.optimization.gradient.detect_anomalies

    stability_manager = StabilityManager(  # noqa: F841
        clip_grad_norm=gradient_clip_val,
        detect_anomalies=detect_anomalies,
    )
    logging_service.log_info("Stability Manager active")
    run._is_rank_zero = _is_rank_zero
    run._resolved_rank = _resolved_rank
