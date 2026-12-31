"""Owner table for the constructor-owner gate (``test_constructor_owners.py``).

Each rule names one component declared a single source of truth and the sites that
may call it, as ``(path, Class.method qualname, reason)``. The first site of a rule
is its owner; the rest are deliberate extra sites, each with the reason it is not a
second owner. Every site here must match at least one live call, or the gate fails
it as stale: a sanctioned site that no longer exists would silently cover the next
call that reuses its name.

Sites that are neither owners nor deliberate are debt, recorded as per-file counts
in ``baselines/constructor_owners.json`` and allowed only to fall. The run-scoped
components (builders, loss and metric computers, k-space processes, stores) are in
``_constructor_owner_table_run.py``; the per-call ones in
``_constructor_owner_table_runtime.py``.
"""

from __future__ import annotations

from ._constructor_owner_table_run import RUN_RULES
from ._constructor_owner_table_runtime import RUNTIME_RULES
from ._constructor_owners import Rule

_S = "spectramr."
_P = "src/spectramr/"
_OWNER = "owner"
_DERIVED = "derived copy of an already-loaded settings object, never a re-read of the YAML"
_FROZEN = "rebuilds the settings a finished run froze into its resolved-config artifact"
_CHECKS = "loading the YAML against the schema is what the command checks"

_CORE_RULES: tuple[Rule, ...] = (
    Rule(
        key="training_settings",
        target=(_S + "config.settings", "TrainingSettings"),
        calls=("", "from_yaml", "model_validate", "model_validate_json", "model_construct"),
        owners=(
            (_P + "main.py", "__common_train_setup", _OWNER),
            (_P + "main.py", "begin_inference_run", _OWNER),
            (_P + "infrastructure/validation/inference_settings.py", "_resolve", _OWNER),
            (
                _P + "infrastructure/validation/resolved_config_rebuild.py",
                "settings_from_resolved_config",
                _FROZEN,
            ),
            (_P + "config/overrides.py", "apply_overrides", _DERIVED + " (CLI -O overrides)"),
            (
                _P + "pipelines/stress_test.py",
                "run_stress_test",
                "another object: the arm `measured_scan` names, read for its scan settings",
            ),
            (
                _P + "infrastructure/training/strategies/pipeline_strategy.py",
                "MultiTrainingStrategy._merge_stage_config",
                _DERIVED + " (per pipeline stage)",
            ),
            (
                _P + "application/hpo/study.py",
                "resolve_study",
                "entry point: the study's base arm (`spectramr hpo`), built once per study",
            ),
            (
                _P + "pipelines/ablation.py",
                "create_ablation_variant",
                _DERIVED + " (per ablation variant)",
            ),
            (_P + "cli/commands/audit_one.py", "_audit_one", _CHECKS + " (`audit`)"),
            (
                _P + "cli/commands/audit_bulk.py",
                "_audit_bulk",
                _CHECKS + " (`audit` over a tree, one load per YAML)",
            ),
            (
                _P + "cli/commands/session_export.py",
                "session_export",
                "`session-export`: an entry point of its own, one load of the arm it exports",
            ),
            (_P + "cli/diagnostics.py", "run_doctor", _CHECKS + " (`doctor`)"),
            (
                _P + "cli/launch.py",
                "_run_dir_of",
                "submits a job and only reads where the arm's earlier run wrote its CPU profile",
            ),
            (
                _P + "cli/audit_plan_novel_cli.py",
                "_ksd_block",
                "entry point: `audit-ksd` reads the arm's audit.ksd block, one load per command",
            ),
            (
                _P + "pipelines/make_resolve.py",
                "_resolve_settings",
                "entry point: the make_* scripting API given a YAML path instead of a settings object",
            ),
        ),
    ),
    Rule(
        key="data_pipeline_director",
        target=(
            _S + "infrastructure.builders.directors.data_pipeline_director",
            "DataPipelineDirector",
        ),
        owners=(
            (
                _P + "infrastructure/training/builders/data_builder.py",
                "DataBuilder.build_train_val_loaders",
                _OWNER,
            ),
            (
                _P + "infrastructure/builders/directors/mixed.py",
                "_side_director",
                "the second source of a mixed epoch (data.mixed.real or the other item kind of "
                "scanner_twin.item_mix); the run's director is the other",
            ),
            (
                _P + "pipelines/infer_director.py",
                "run_infer_through_director",
                "the inference run's one loader, over an inference-only derived config",
            ),
            (
                _P + "pipelines/session_export.py",
                "export_sessions",
                "`session-export`: the arm's validation loader, in a process that trains nothing",
            ),
            (
                _P + "infrastructure/checkpoint_ops/runner_io.py",
                "build_loaders",
                "`checkpoint-op run`: the operation's declared loaders, built once each group, in an operation process",
            ),
            (
                _P + "infrastructure/builders/directors/test_split.py",
                "build_test_loader",
                "the held-out test split: a derived config the train director never sees",
            ),
            (
                _P + "infrastructure/builders/directors/multi_domain.py",
                "build_multi_domain_dataloaders",
                "multi-domain: one sub-director per declared domain, over per-domain overrides",
            ),
            (
                _P + "cli/commands/audit_plane.py",
                "_preflight",
                "`audit`: the plane's refusals over the arm's config, no dataset or loader built",
            ),
            (
                _P + "infrastructure/builders/directors/multi_domain.py",
                "build_multi_domain_val_loader",
                "multi-domain validation: per-domain overrides, as above",
            ),
        ),
    ),
    Rule(
        key="build_container",
        target=(_S + "bootstrap", "build_container"),
        owners=(
            (_P + "pipelines/training/pipeline/bootstrap_phase.py", "bootstrap_run", _OWNER),
            (
                _P + "main.py",
                "__common_train_setup",
                "--dry-run only: validates the container and returns before any training",
            ),
            (
                _P + "pipelines/fit.py",
                "_build_evaluation_loop",
                "evaluate-only run: no training pipeline is built in the same process",
            ),
        ),
    ),
    Rule(
        key="init_container",
        target=(_S + "infrastructure.di.di_container", "init_container"),
        owners=((_P + "bootstrap.py", "build_container", _OWNER),),
    ),
    Rule(
        key="model_ema",
        target=(_S + "infrastructure.optimization.ema", "ModelEma"),
        owners=(
            (
                _P + "infrastructure/training/builders/model_builder.py",
                "ModelBuilder.build_ema",
                _OWNER,
            ),
        ),
    ),
    Rule(
        key="metrics_tracker",
        target=(_S + "infrastructure.services.metrics_tracker", "MetricsTracker"),
        owners=((_P + "bootstrap.py", "build_container", _OWNER),),
    ),
    Rule(
        key="logging_service_factory_create",
        target=(_S + "infrastructure.services.logging_service", "LoggingServiceFactory"),
        calls=("create",),
        owners=((_P + "bootstrap.py", "build_container", _OWNER),),
    ),
    Rule(
        key="checkpoint_store",
        target=(_S + "infrastructure.checkpointing.facade", "CheckpointStore"),
        owners=((_P + "bootstrap.py", "build_container", _OWNER),),
    ),
    Rule(
        key="device_manager",
        target=(_S + "infrastructure.services.device_manager", "DeviceManager"),
        owners=((_P + "bootstrap.py", "build_container", _OWNER),),
    ),
    Rule(
        key="open_tensorboard",
        # A method of the DI-resolved logging service, so any receiver counts.
        target=(_S + "infrastructure.services.logging_service", "LoggingService"),
        calls=("open_tensorboard",),
        any_receiver=True,
        owners=((_P + "pipelines/training/pipeline/observers.py", "open_observers", _OWNER),),
    ),
    Rule(
        key="get_metric_in_training_builders",
        # Metrics are built by the registry's consumers, not by a training builder.
        target=(_S + "core.metrics.registry", "get_metric"),
        scope=_P + "infrastructure/training/builders/",
    ),
)
RULES: tuple[Rule, ...] = (*_CORE_RULES, *RUN_RULES, *RUNTIME_RULES)
