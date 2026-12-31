"""Per-array-task dispatch for the SLURM experiment array (WS-4).

This is the Python SSOT for the fragile body that used to live inline in
``scripts/training/dispatch_experiments.sbatch``: resolve the config for THIS
array index from a manifest, optionally cap the iteration budget (smoke runs),
run the Tier-0/1 audit pre-flight, then launch training with the verb the arm's
own ``parallel.strategy`` requires.

Two launch verbs, not one
-------------------------
``spectramr train`` is a single process and never calls ``setup_distributed``,
so an arm declaring ddp / fsdp / deepspeed builds its whole training
environment and then raises out of ``_require_process_group`` at Stage B —
correctly, because the framework refuses to quietly run single-process, but
only after the audit and the model build have been paid for. That took 36 of
the 45 tasks in array 8589967 (2026-09-12), every one of them a kspace_filling
arm declaring ``parallel.strategy: deepspeed``. Such arms are launched here
under ``torch.distributed.run`` with the ``train-distributed`` verb instead;
:func:`build_launch_argv` owns that choice and
:func:`requires_process_group` owns the predicate behind it.

Why it moved out of bash
------------------------
The ``TRAIN_ITERS`` cap was a ``grep | sed | … || true`` pipeline under
``set -euo pipefail``. It aborted whole arrays in production **twice**: a config
that omits ``eval_interval`` makes the ``grep`` exit 1, and ``set -e`` then kills
the task right after the header, before training (job 7145522 — all 56
mrixfields tasks). Reimplemented here, the cap is a plain YAML parse:
``load_yaml_strict`` strips inline comments natively (no ``sed``), refuses a repeated key, and
``dict.get → None`` handles a missing key explicitly (no ``set -e`` foot-gun).

Torch-free by design
--------------------
This module imports only stdlib + PyYAML, and ``spectramr.cli`` package init is
torch-free, so ``python -m spectramr.cli.manifest_dispatch`` runs on a torch-less
interpreter. The dispatcher's ``--dry-run`` path (the unit tests) therefore
needs no GPU/torch; the real audit + train are shelled out to
``python -m spectramr.cli`` AFTER the venv is activated, so the heavy imports
happen in the right interpreter.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from spectramr.cli.inference_dispatch import (
    REGRADE_ONLY_ATTR,
    checkpoint_for_task,
    inference_run_dir,
    inference_verb_args,
    write_source,
)
from spectramr.config.io import load_yaml_strict
from spectramr.core.dispatch_snapshot import (
    DispatchSnapshotError,
    allow_drift_requested,
    manifest_entries,
    verify_snapshot,
)
from spectramr.core.env_names import (
    SPECTRAMR_DISPATCH_SNAPSHOT_RECORD,
    SPECTRAMR_WALL_CLOCK_MARKER,
)
from spectramr.core.run_artifacts import reverse_override_from_lines, user_overrides_from_lines
from spectramr.infrastructure.checkpointing.layout import CheckpointLayout, run_dir_of
from spectramr.infrastructure.validation.resolved_config_rebuild import regrade_declared
from spectramr.tools.dispatch_snapshot_cli import report_snapshot

#: Default per-arm log/audit root, relative to the repo root (mirrors the old
#: ``DISPATCH_DIR`` default in the .sbatch).
_DEFAULT_DISPATCH_DIR = "experiments/results/dispatch"


def _read_arm(config: str | Path) -> dict:
    """The arm YAML as a raw mapping; a repeated key raises ``DuplicateKeyError``."""
    return load_yaml_strict(Path(config).read_text()) or {}


def resolve_manifest_config(manifest_path: str | Path, index: int) -> str:
    """Return the config path on line ``index`` (0-based) of ``manifest_path``.

    Blank lines are ignored (a trailing newline is not a phantom arm). Raises
    :class:`IndexError` with an "out of range" message when ``index`` is outside
    ``[0, N)`` — the dispatcher turns that into a non-zero exit so SLURM marks
    the task failed rather than silently training nothing.
    """
    # The snapshot record is keyed by these same entries, so one parser serves both.
    configs = manifest_entries(manifest_path)
    n = len(configs)
    if index < 0 or index >= n:
        raise IndexError(
            f"SLURM_ARRAY_TASK_ID={index} out of range [0, {n}) for manifest {manifest_path}"
        )
    return configs[index]


def _read_capped_key(
    cfg: dict,
    section: str,
    key: str,
    *,
    block: str | None = None,
    legacy_key: str | None = None,
) -> int | None:
    """Read a declared int out of ``cfg[section]``, or ``None`` if absent.

    ``(cfg.get(section) or {})`` tolerates a section that is missing OR present
    but null (``validation:`` with no body) — the two shapes that broke the bash
    grep. A present-but-non-int value is a config error and is left to surface
    downstream rather than silently coerced.

    ``block`` is the sub-block the leaf lives in today and is read first;
    ``legacy_key`` is its pre-decomposition flat spelling, read only if the
    canonical location is absent. Both are needed because this is a raw YAML
    read *on purpose* — the cap must see the DECLARATION, before the loader
    supplies a default — so nothing folds the legacy spelling on our behalf.

    ``validation.eval_interval`` became ``validation.schedule.interval_steps``
    on 2026-07-31, after which a migrated arm answered ``None`` here. That is the
    safe direction for the cap itself (absent reads as "cap it"), but it left the
    "already fires within the capped run" branch unreachable and turned the
    documented cap-not-inflate contract into an INFLATE for any arm declaring a
    smaller interval than the cap.
    """
    body = cfg.get(section) or {}
    if block is not None:
        nested = (body.get(block) or {}).get(key)
        if nested is not None:
            return int(nested)
    value = body.get(key)
    if value is None and legacy_key is not None:
        value = body.get(legacy_key)
    return None if value is None else int(value)


def compute_iter_cap_overrides(
    config_path: str | Path, train_iters: int
) -> tuple[list[str], list[str]]:
    """Compute the ``--override`` args for a ``TRAIN_ITERS`` smoke cap.

    Caps BOTH ``training.max_iterations`` AND ``validation.schedule.interval_steps`` so a
    short run actually reaches a validation step — capping iterations alone is a
    trap (most arms set ``eval_interval`` to 2500, so a 100-iter run never
    validates; pitfall #10). Both are CAPS, not forced values: an arm declaring a
    smaller budget (a 1-shot calibration) is never inflated.

    Returns ``(override_args, messages)`` — ``override_args`` is a flat
    ``["--override", "k=v", …]`` list ready to splat into the train command;
    ``messages`` are human ``[TRAIN] …`` lines explaining each cap decision.
    """
    cfg = _read_arm(config_path)
    cfg_iters = _read_capped_key(cfg, "training", "max_iterations")
    cfg_eval = _read_capped_key(
        cfg,
        "validation",
        "interval_steps",
        block="schedule",
        legacy_key="eval_interval",
    )

    overrides: list[str] = []
    messages: list[str] = []

    # max_iterations: cap-not-inflate.
    if cfg_iters is None or cfg_iters > train_iters:
        eff_iters = train_iters
        overrides += ["--override", f"training.max_iterations={eff_iters}"]
    else:
        eff_iters = cfg_iters
        messages.append(
            f"[TRAIN] keeping config max_iterations={cfg_iters} (<= cap "
            f"{train_iters}); short/calibration arm not inflated"
        )

    # The validation interval shrinks to the effective iteration count so validation fires
    # at least once (on the final step), unless it already fires within the run.
    if cfg_eval is None or cfg_eval > eff_iters:
        overrides += ["--override", f"validation.schedule.interval_steps={eff_iters}"]
        shown = "unset" if cfg_eval is None else cfg_eval
        messages.append(
            f"[TRAIN] capping validation.schedule.interval_steps {shown}->{eff_iters} so "
            "validation runs within the capped run"
        )
    else:
        messages.append(
            f"[TRAIN] keeping config interval_steps={cfg_eval} (<= {eff_iters}); "
            "already fires within the capped run"
        )
    qm_overrides, qm_messages = _quality_matching_smoke_caps(cfg)
    sched_overrides, sched_messages = _scheduler_warmup_caps(cfg, eff_iters)
    loss_overrides, loss_messages = _loss_warmup_cap(cfg)
    return (
        overrides + qm_overrides + sched_overrides + loss_overrides,
        messages + qm_messages + sched_messages + loss_messages,
    )


#: Every spelling a scheduler warm-up length can take under ``optimization``. Each
#: home is merged by ``resolve_scheduler_spec``, and two disagreeing non-zero
#: values raise, so a smoke cap must rewrite every declared home to one value.
_SCHEDULER_WARMUP_HOMES: tuple[tuple[str, ...], ...] = (
    ("warmup_steps",),
    ("scheduler", "warmup_steps"),
    ("scheduler", "warm_up_epochs"),
    ("scheduler", "kwargs", "warmup_steps"),
    ("scheduler", "kwargs", "warm_up_epochs"),
    ("lr_scheduler_kwargs", "warmup_steps"),
    ("lr_scheduler_kwargs", "warm_up_epochs"),
)


def _node_at(cfg: dict, keys: tuple[str, ...]) -> object:
    node: object = cfg
    for part in keys:
        node = node.get(part) if isinstance(node, dict) else None
    return node


def _scheduler_warmup_caps(cfg: dict, eff_iters: int) -> tuple[list[str], list[str]]:
    """Cap a declared scheduler warm-up so the smoke run leaves optimizer steps after it.

    ``resolve_scheduler_spec`` raises when ``warmup_steps`` reaches
    ``max_iterations // accumulation_steps``. A quarter of the optimizer steps keeps
    the warm-up shape at smoke length. An undeclared warm-up is left undeclared.
    """
    opt = cfg.get("optimization") or {}
    accum = _node_at(opt, ("gradient", "accumulation_steps"))
    if accum is None:
        accum = opt.get("gradient_accumulation_steps")
    period = eff_iters // max(1, int(accum or 1))
    declared = {
        keys: int(value)
        for keys in _SCHEDULER_WARMUP_HOMES
        if (value := _node_at(opt, keys)) is not None and int(value) > 0
    }
    if not declared:
        return [], []
    if period <= 1:
        # No cap can leave a schedule after the warm-up; the scheduler's own error stands.
        return [], [f"[TRAIN] scheduler warm-up left as declared: only {period} optimizer step(s)"]
    # Disagreeing homes already raised in the resolver, so every declared value is equal.
    current = next(iter(declared.values()))
    target = min(current, max(1, period // 4))
    if target == current:
        return [], []
    overrides: list[str] = []
    for keys in declared:
        overrides += ["--override", f"optimization.{'.'.join(keys)}={target}"]
    message = f"[TRAIN] capping scheduler warm-up {current}->{target} (period {period} steps)"
    return overrides, [message]


#: The loss warm-up gate's one reader (``models/losses/weights.py``).
LOSS_WARMUP_KEY = "losses.reconstruction.warmup_iterations"


def _loss_warmup_cap(cfg: dict) -> tuple[list[str], list[str]]:
    """Open the loss warm-up gate at smoke length.

    The gate zeroes every spatial loss for ``warmup_iterations`` steps. At smoke length
    that holds an L1-only arm at zero for the whole run, so the cap is 0. An absent key
    still gates, because the schema default is non-zero.
    """
    from spectramr.config.schemas.loss import ReconstructionLossesConfig

    declared = _node_at(cfg, tuple(LOSS_WARMUP_KEY.split(".")))
    effective = (
        ReconstructionLossesConfig.model_fields["warmup_iterations"].default
        if declared is None
        else int(declared)
    )
    if effective <= 0:
        return [], []
    shown = "unset" if declared is None else declared
    return (
        ["--override", f"{LOSS_WARMUP_KEY}=0"],
        [f"[TRAIN] capping {LOSS_WARMUP_KEY} {shown}->0 so the smoke exercises the losses"],
    )


#: Volumes a smoke-capped quality-matching arm synthesises.
QM_SMOKE_SYNTH_VOLUMES = 4


def _quality_matching_smoke_caps(cfg: dict) -> tuple[list[str], list[str]]:
    """Cap the fit seeds and synthesis of a quality-matching arm under ``TRAIN_ITERS``.

    The fit and the synthesis run in full on the first batch, so ``max_iterations``
    bounds neither. ``max_evals`` is left alone: a small budget trips the fit's own
    ``DegenerateFitError`` gate on a correct chain.
    """
    qm = (cfg.get("training") or {}).get("quality_matching")
    if not isinstance(qm, dict):
        return [], []
    overrides: list[str] = []
    messages: list[str] = []
    seeds = qm.get("fit_seeds")
    if seeds is not None and int(seeds) > 1:
        overrides += ["--override", "training.quality_matching.fit_seeds=1"]
        messages.append(f"[TRAIN] capping quality_matching.fit_seeds {seeds}->1")
    synth = qm.get("max_synth_volumes")
    if synth is None or int(synth) > QM_SMOKE_SYNTH_VOLUMES:
        overrides += [
            "--override",
            f"training.quality_matching.max_synth_volumes={QM_SMOKE_SYNTH_VOLUMES}",
        ]
        shown = "unset" if synth is None else synth
        messages.append(
            f"[TRAIN] capping quality_matching.max_synth_volumes {shown}->{QM_SMOKE_SYNTH_VOLUMES}"
        )
    return overrides, messages


def read_parallel_strategy(config_path: str | Path) -> str:
    """Return the arm's DECLARED ``parallel.strategy``, or the schema default.

    A raw YAML read on purpose, for the same reason the iteration cap is one:
    the launch verb must be decided from what the file says, in a torch-free
    interpreter, before anything loads the config. An absent ``parallel`` block
    (or a present-but-null one, the shape that broke the old bash grep) reads as
    ``"none"`` — which is the schema default, so the two agree.
    """
    cfg = _read_arm(config_path)
    parallel = cfg.get("parallel") or {}
    strategy = parallel.get("strategy") if isinstance(parallel, dict) else None
    return "none" if strategy is None else str(strategy)


def declares_parameter_free_arm(config_path: str | Path) -> bool:
    """Whether the arm's registered model CLASS declares ``parameter_free``.

    A classical solver has nothing to train, so ``spectramr train`` refuses it without
    ``--validate-only``. The answer is asked of the class (``core.parameter_free`` is the
    owner: a model declares the attribute, nothing infers it), never of a list of
    model types spelled here. A config with no ``model_type`` answers ``False`` without
    touching the registry, so the registry walk is paid only by arms that name a model.

    Raises :class:`ImportError` on a torch-less interpreter, and :class:`ValueError` for a
    ``model_type`` the registry does not know (non-negotiable 3): the caller decides
    whether the first is fatal.
    """
    from spectramr.domain.exceptions import ConfigurationError

    cfg = _read_arm(config_path)
    try:
        strategy_builds_nothing = _strategy_builds_no_optimizer_arm(cfg)
    except (ConfigurationError, ImportError, AttributeError) as exc:
        # The arm still runs; its own build reports the same strategy error, per arm.
        print(f"[STRATEGY-UNRESOLVED] {config_path}: {exc}")
        strategy_builds_nothing = False
    if strategy_builds_nothing:
        return True
    model = cfg.get("model") or {}
    model_type = model.get("model_type") if isinstance(model, dict) else None
    if not model_type:
        return False
    from spectramr.core.parameter_free import class_is_parameter_free
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import get_model_class

    populate_model_registry()
    return class_is_parameter_free(get_model_class(str(model_type)))


def _strategy_builds_no_optimizer_arm(cfg: dict) -> bool:
    """Whether the arm's strategy class declares ``builds_no_optimizer``.

    Mirrors the training-side answer (``OptimizationBuilder``) so the dispatcher routes such
    an arm to ``--validate-only`` the same way the run guard does.
    """
    from types import SimpleNamespace

    from spectramr.core.parameter_free import strategy_builds_no_optimizer
    from spectramr.domain.exceptions import ConfigurationError  # noqa: F401  (documents the raise)
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    training = cfg.get("training") or {}
    if not isinstance(training, dict) or not isinstance(training.get("strategy_class"), str):
        return False
    view = SimpleNamespace(
        training=SimpleNamespace(
            strategy_class=training["strategy_class"],
            training_mode=training.get("training_mode"),
        )
    )
    return strategy_builds_no_optimizer(TrainingStrategyFactory().get_strategy_class(view))


def requires_process_group(strategy: str) -> bool:
    """True when *strategy* cannot run without an initialised process group.

    Asked of the strategy plugins themselves, through the same registry query
    ``spectramr.cli.profile_preflight`` uses, so a backend added tomorrow
    answers for itself. Spelling the set here as ``{"ddp", "fsdp", "deepspeed"}``
    would be a second owner of a fact the registry already holds
    (non-negotiable 17), and wrong in a way nothing would report: ``dp`` is
    ``nn.DataParallel`` and genuinely single-process, so the tempting
    ``strategy != "none"`` shorthand would send it to torchrun for no reason.

    Raises :class:`ImportError` on a torch-less interpreter — the caller decides
    whether that is fatal (it is, for a real launch) or merely unreportable (the
    dry run).
    """
    from spectramr.cli.profile_preflight import process_group_strategies

    return strategy in process_group_strategies()


def resolve_rendezvous_port(env: dict[str, str] | None = None) -> int:
    """A rendezvous port no sibling array task on this node will also pick.

    Derived from ``SLURM_JOB_ID``, which is **unique per array task** — the id
    shared by the whole array is ``SLURM_ARRAY_JOB_ID``. That matters because
    two tasks do land on one node (31 and 35 of array 8589967 both ran on
    compute-2-5), and a port derived from the shared id would have them fight
    over one socket.

    Falls back to a port the OS picks when there is no scheduler, and also when
    the derived one is already taken — a derived port is collision-free against
    other *array tasks*, not against whatever else is on the node.
    """
    import socket

    job_id = (env if env is not None else os.environ).get("SLURM_JOB_ID", "")
    if job_id.isdigit():
        candidate = 20000 + (int(job_id) % 20000)
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", candidate))
            except OSError:
                pass
            else:
                return candidate
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def build_launch_argv(
    config: str,
    overrides: list[str],
    resume: bool | None,
    *,
    distributed: bool,
    nproc_per_node: int = 1,
    master_port: int = 29500,
    verb: str = "train",
    verb_args: list[str] | None = None,
) -> list[str]:
    """The complete argv for this arm's launch.

    ``verb`` is the pipeline the array runs on every arm — ``train`` unless the
    submitter named another one (``spectramr <verb>`` in the wrapper's command
    form). It must accept the config as a ``--config`` FLAG, which is what
    ``launch.PIPELINE_VERBS`` enumerates and :func:`validate_verb_plan` checks;
    the process-group upgrade below is ``train``-only, so pairing it with any
    other verb is a caller bug rather than a config the launch should guess at.

    ``verb_args`` are the submitter's own trailing flags and land LAST, after
    the overrides, so a flag the submitter spells wins the argparse last-one-wins
    contest against anything this function put there.

    Single-process arms keep ``spectramr.cli train``. A ``distributed`` arm gets
    ``torch.distributed.run`` + the ``train-distributed`` verb, which is the only
    spelling that calls ``setup_distributed`` and therefore the only one under
    which ddp / fsdp / deepspeed reach ``adopt`` with a process group to use.

    ``sys.executable -m torch.distributed.run``, never a bare ``torchrun`` on
    PATH: the venv is the torch SSOT, and a PATH ``torchrun`` can belong to a
    different interpreter — the same shadowing class of failure the .sbatch's
    FreeSurfer scrub exists for.

    The rendezvous is **static, on loopback**, not ``--standalone``. Each array
    task is ``--nodes=1``, so there is nothing to rendezvous across — and
    ``--standalone`` selects the c10d *dynamic* backend, whose store server
    resolves ``socket.gethostname()`` no matter what endpoint it is handed. On a
    host whose own name is not resolvable that hangs for the full 300 s store
    timeout and then dies with ``DistNetworkError: client socket has timed out
    … trying to connect to (<hostname>, <port>)``, which names neither the cause
    nor the fix. Observed here, and an unnecessary dependency in any case: a
    single-node launch needs loopback and nothing more. ``127.0.0.1`` is always
    resolvable. :func:`resolve_rendezvous_port` keeps two tasks on one node
    apart.

    ``--resume`` and the overrides are spelled identically for both verbs;
    ``train-distributed`` takes the same flags. The spelling is ``if-present``,
    not ``auto``: an array task that is requeued at the wall clock re-runs this
    exact command, so the first attempt has no checkpoint to find and ``auto``
    would fail it outright.
    """
    if distributed and verb != "train":
        raise ValueError(
            f"the process-group upgrade is train-only, got verb {verb!r} with "
            "distributed=True"
        )
    if not distributed:
        args = [sys.executable, "-m", "spectramr.cli", verb, "--config", config]
    else:
        from spectramr.infrastructure.execution.process_group import (
            DISTRIBUTED_TRAIN_VERB,
            process_group_args,
        )

        prefix = process_group_args(nproc_per_node, master_port)
        args = [sys.executable, *prefix, DISTRIBUTED_TRAIN_VERB, "--config", config]
    if resume:
        args += ["--resume", "if-present"]
    return args + overrides + list(verb_args or [])




def output_dir_override(output_base: str | Path, config: str | Path) -> list[str]:
    """Return the overrides that put THIS task's whole run under ``<base>/<stem>``.

    The campaign orchestrator records ``<base>/<stem>`` as the arm's
    ``output_dir`` and its ``_discover_results`` selects from that run's
    ``checkpoints/``; the two MUST agree, so the path is computed the same way
    on both sides.

    Checkpoints follow ``training.output_dir`` with no override of their own:
    the writer and ``--resume if-present`` both use ``<output_dir>/checkpoints``.
    The log directory is a separate key, so it moves explicitly, and so does every
    other identity path the arm declares.
    """
    cfg_path = Path(config)
    cfg = _read_arm(cfg_path) if cfg_path.is_file() else {}
    return _run_dir_overrides(Path(output_base) / cfg_path.stem, cfg)


def _run_dir_overrides(out: Path, cfg: dict | None = None) -> list[str]:
    overrides = [
        "--override",
        f"training.output_dir={out}",
        "--override",
        f"logging.sinks.dir={out / 'logs'}",
    ]
    return overrides + _declared_identity_overrides(out, cfg or {})


def _declared_identity_overrides(out: Path, cfg: dict) -> list[str]:
    """Rebase the arm's other declared identity paths (``metrics.output_dir``, ...) onto ``out``.

    Left alone they kept naming the standalone arm's tree, so a routed run wrote its
    metrics into another run's directory. A path under the declared
    ``training.output_dir`` keeps its suffix; any other keeps its basename.
    """
    from spectramr.infrastructure.validation.config_health_checker import IDENTITY_PATHS

    declared_root = (cfg.get("training") or {}).get("output_dir")
    overrides: list[str] = []
    for dotted in IDENTITY_PATHS:
        if dotted in ("training.output_dir", "logging.sinks.dir"):
            continue
        node: object = cfg
        for part in dotted.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if not node:
            continue
        value = Path(str(node))
        try:
            rebased = out / value.relative_to(declared_root) if declared_root else out / value.name
        except ValueError:
            rebased = out / value.name
        overrides += ["--override", f"{dotted}={rebased}"]
    return overrides


SMOKE_DIR_SUFFIX = "__smoke"


def smoke_output_overrides(config: str | Path, producers: dict[str, str]) -> list[str]:
    """Overrides that put a ``TRAIN_ITERS`` smoke run beside the arm's output, not in it.

    ``--prod`` resumes whatever ``<output_dir>/checkpoints`` holds, so a 50-iteration
    smoke sharing the directory became the starting point of the full run (cluster job
    17897276: ``start_iteration`` 50, scheduler ``T_max`` 50).
    """
    cfg = _read_arm(config)
    declared = (cfg.get("training") or {}).get("output_dir")
    if not declared:
        raise ValueError(
            f"{config}: training.output_dir is not declared, so the smoke run cannot be "
            "kept out of the arm's real checkpoints. Declare it, or route with --output-base."
        )
    out = Path(declared)
    overrides = _run_dir_overrides(out.with_name(out.name + SMOKE_DIR_SUFFIX), cfg)
    # A QM arm writes its calibration and synthetic pairs to a second directory, the
    # one its stage-2 arm reads; a smoke must not overwrite the production artifact.
    qm = (cfg.get("training") or {}).get("quality_matching")
    qm_out = qm.get("output_dir") if isinstance(qm, dict) else None
    if qm_out:
        qm_path = Path(qm_out)
        smoke_qm = qm_path.with_name(qm_path.name + SMOKE_DIR_SUFFIX)
        overrides += ["--override", f"training.quality_matching.output_dir={smoke_qm}"]
    for dotted in UPSTREAM_CHECKPOINT_KEYS:
        redirected = smoke_upstream_path(cfg, dotted, producers)
        if redirected is not None:
            overrides += ["--override", f"{dotted}={redirected}"]
    return overrides


#: Dotted keys that name a checkpoint written by another arm's run directory.
UPSTREAM_CHECKPOINT_KEYS: tuple[str, ...] = (
    "model.warm_start.vae_checkpoint_path",
    "model.checkpoint_path",
)


def declared_checkpoint(cfg: dict, dotted: str) -> str | None:
    """The string a config declares at ``dotted``, or ``None`` when absent or not a path."""
    value = _node_at(cfg, tuple(dotted.split(".")))
    return value if isinstance(value, str) and value else None


def manifest_output_dirs(configs: list[str]) -> dict[str, str]:
    """Run directory (as the YAML writes it) -> the manifest arm that writes it."""
    return _output_dir_producers({c: _read_arm(c) for c in configs})


def _output_dir_producers(parsed: dict[str, dict]) -> dict[str, str]:
    producers: dict[str, str] = {}
    for c, cfg in parsed.items():
        declared = (cfg.get("training") or {}).get("output_dir")
        if declared:
            producers[str(Path(declared))] = c
    return producers


def smoke_upstream_path(cfg: dict, dotted: str, producers: dict[str, str]) -> Path | None:
    """The smoke path a stage-2 key is redirected to, or ``None`` to keep the production path.

    Only an upstream arm in the same manifest is redirected: only that arm runs a smoke
    that writes the file. Any other upstream stays on its production checkpoint, and a
    missing production file fails at audit, not as a skip.
    """
    ref = declared_checkpoint(cfg, dotted)
    upstream = run_dir_of(ref) if ref else None
    if upstream is None or str(upstream) not in producers:
        return None
    return upstream.with_name(upstream.name + SMOKE_DIR_SUFFIX) / Path(ref).relative_to(upstream)


def missing_smoke_upstream(config: str | Path, producers: dict[str, str]) -> str | None:
    """Name the redirected smoke upstream checkpoint that the run did not produce.

    ``None`` when no key is redirected, or every redirected file exists.
    """
    cfg = _read_arm(config)
    for dotted in UPSTREAM_CHECKPOINT_KEYS:
        redirected = smoke_upstream_path(cfg, dotted, producers)
        if redirected is not None and not redirected.is_file():
            return f"{dotted} = {redirected} was not produced"
    return None


def _skip_for_missing_smoke_upstream(
    config: str, train_iters: int | None, verb: str, producers: dict[str, str]
) -> str | None:
    """A smoke stage-2 arm whose in-manifest upstream smoke wrote no checkpoint: the skip line.

    A reported skip, not a crash: the upstream smoke may have failed, and the parser
    classifies the ``[SKIP-UPSTREAM]`` line as ``upstream_missing``. Prod is never
    skipped, so a missing production upstream still fails loudly.
    """
    if train_iters is None or verb != "train":
        return None
    missing = missing_smoke_upstream(config, producers)
    if missing is None:
        return None
    return (
        f"[SKIP-UPSTREAM] {config}: {missing}; the upstream smoke arm did not produce "
        "it, so this stage-2 smoke is not run"
    )


def _upstream_deps(configs: list[str]) -> dict[str, list[str]]:
    """Each manifest arm -> the manifest arms whose output it reads (self-edges dropped)."""
    parsed = {c: _read_arm(c) for c in configs}
    producers = _output_dir_producers(parsed)
    deps: dict[str, list[str]] = {}
    for c, cfg in parsed.items():
        ups: list[str] = []
        for dotted in UPSTREAM_CHECKPOINT_KEYS:
            ref = declared_checkpoint(cfg, dotted)
            upstream = run_dir_of(ref) if ref else None
            up = producers.get(str(upstream)) if upstream is not None else None
            if up is not None and up != c and up not in ups:
                ups.append(up)
        deps[c] = ups
    return deps


#: Written beside the level manifests: the unsplit arm list, so a later level can
#: still find the arm in an earlier level that produces its upstream checkpoint.
FULL_MANIFEST_NAME = "levels_full_manifest.txt"


def smoke_producers(manifest: str | Path) -> dict[str, str]:
    """Output-dir producers for ``manifest``, read from the unsplit manifest when it is a level."""
    full = Path(manifest).with_name(FULL_MANIFEST_NAME)
    entries = manifest_entries(manifest)
    if full.is_file():
        everything = manifest_entries(full)
        if set(entries) <= set(everything):
            entries = everything
    return manifest_output_dirs(entries)


def manifest_levels(configs: list[str]) -> list[list[str]]:
    """Group arms so every in-manifest upstream sits in an earlier level.

    Level 0 holds the arms with no in-manifest upstream; each other arm sits one level
    above its deepest upstream. Order within a level follows the manifest. A cycle raises.
    """
    deps = _upstream_deps(configs)
    level: dict[str, int] = {}
    visiting: set[str] = set()

    def depth(c: str) -> int:
        if c in level:
            return level[c]
        if c in visiting:
            raise ValueError(f"upstream cycle through {c}; a manifest cannot order it")
        visiting.add(c)
        d = 1 + max((depth(u) for u in deps[c]), default=-1)
        visiting.discard(c)
        level[c] = d
        return d

    for c in configs:
        depth(c)
    levels: list[list[str]] = [[] for _ in range(max(level.values(), default=-1) + 1)]
    for c in configs:
        levels[level[c]].append(c)
    return levels


def order_upstream_first(configs: list[str]) -> list[str]:
    """Reorder manifest entries so each arm follows the arm whose output it reads."""
    return [c for lvl in manifest_levels(configs) for c in lvl]


def yield_marker_path(dispatch_dir: str | Path, name: str, index: int) -> Path:
    """Where THIS task's run announces that it stopped at the wall.

    The launcher names it and exports it, and the run obeys — so there is no
    second derivation to disagree with (non-negotiable 17). Keyed by arm and
    array index because one dispatch directory serves the whole array.
    """
    return Path(dispatch_dir) / f"yield_{name}_{index}.json"


def requeue_this_task(marker: Path) -> bool:
    """Ask Slurm to re-run this array task so training continues.

    Returns ``True`` when Slurm accepted the requeue. A refusal is REPORTED with
    the manual chain command rather than swallowed: a run that yielded and was
    not requeued has stopped for good, and looks identical to one that finished.
    """
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        print(
            f"[WallClock] {marker} present but SLURM_JOB_ID is unset — not under "
            "Slurm, so nothing to requeue. Re-run the same command to continue "
            "from the checkpoint.",
            file=sys.stderr,
        )
        return False

    print(f"[WallClock] Yield marker found; requeueing job {job_id} to continue training.")
    try:
        completed = subprocess.run(
            ["scontrol", "requeue", job_id], capture_output=True, text=True, timeout=60
        )
    except subprocess.TimeoutExpired:
        print(
            f"FATAL: `scontrol requeue {job_id}` did not answer within 60 s. This run YIELDED "
            "at the wall clock and is NOT finished; resubmit it with RESUME=1.",
            file=sys.stderr,
        )
        return False
    if completed.returncode == 0:
        return True
    print(
        f"FATAL: `scontrol requeue {job_id}` failed (rc={completed.returncode}): "
        f"{completed.stderr.strip() or completed.stdout.strip()}\n"
        "       This run YIELDED at the wall clock and is NOT finished. Some "
        "clusters disallow requeue; chain it explicitly instead:\n"
        f"         sbatch --dependency=afterany:{job_id} ...  (see "
        "scripts/training/submit_experiment_array.sh)",
        file=sys.stderr,
    )
    return False


def read_overrides_file(path: str | Path) -> list[str]:
    """Read a frozen ``key=value`` override list into ``--override`` args.

    The list is snapshotted to a file at submit time rather than passed through
    ``sbatch --export``, which splits its value on commas: an override such as
    ``data.transforms=["a","b"]`` would arrive truncated, and a truncated override
    still validates and still trains (pitfall 9).

    Blank lines and ``#`` comments are skipped. A line with no ``=``, or an
    empty key, raises rather than being dropped — a silently-ignored override is
    indistinguishable from one that took effect.
    """
    args: list[str] = []
    for lineno, raw in enumerate(Path(path).read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line or not line.split("=", 1)[0].strip():
            raise ValueError(
                f"{path}:{lineno}: override must be 'key=value', got {raw!r}"
            )
        args += ["--override", line]
    return args


def read_verb_args_file(path: str | Path) -> list[str]:
    """Read the submitter's frozen verb args, one per line, in order.

    A file rather than an ``--export`` knob for the same reason as the override
    list: ``sbatch --export`` splits its value on commas, so ``--metrics
    psnr,ssim`` would arrive truncated and the verb would still run (pitfall 9).
    Each line is one argv element and is passed VERBATIM — no splitting, no
    unquoting — so a value keeps its spaces. Blank lines and ``#`` comments are
    dropped.
    """
    return [
        raw
        for raw in Path(path).read_text().splitlines()
        if raw.strip() and not raw.lstrip().startswith("#")
    ]


def verb_option_strings(verb: str) -> frozenset[str]:
    """Option strings the real ``spectramr`` parser accepts for ``verb``.

    Asked of :func:`spectramr.cli.app.build_parser` rather than tabulated here:
    which flags a verb takes is the parser's fact to state, and a second copy
    would keep answering confidently after the first one moved
    (non-negotiable 17). ``build_parser`` is deliberately torch-free, so this
    stays runnable on the torch-less interpreter the dry run and the submit-time
    pre-screen use. An unknown verb yields an empty set.
    """
    return frozenset(opt for a in _verb_actions(verb) for opt in a.option_strings)


def _verb_actions(verb: str) -> list[argparse.Action]:
    from spectramr.cli.app import build_parser

    for action in build_parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            sub_parser = action.choices.get(verb)
            return [] if sub_parser is None else list(sub_parser._actions)
    return []


def validate_verb_plan(verb: str, *, resume: bool, overrides: bool) -> str | None:
    """Why ``verb`` cannot run this array, or ``None`` when it can.

    The array injects the config as ``--config <path>`` and appends the knobs it
    was asked for, so a verb that takes neither is not a preference question: it
    is an argparse error that every task would hit identically, after its queue
    wait and its audit. Reported once here instead — the submit wrapper runs this
    same check before the array is even sized.

    ``launch.PIPELINE_VERBS`` is the membership owner because it enumerates
    exactly the verbs whose config arrives as a flag; ``train-distributed`` is
    absent from it on purpose, being the spelling :func:`build_launch_argv`
    resolves for a process-group arm rather than one a submitter names.
    """
    from spectramr.cli.launch import PIPELINE_VERBS

    if verb not in PIPELINE_VERBS:
        return (
            f"verb {verb!r} cannot be dispatched per array task. The array hands "
            "each arm its config as `--config <path>`, so the verb must accept "
            f"that flag; the ones that do are: {', '.join(PIPELINE_VERBS)}. "
            "`train-distributed` is not named here because it is resolved "
            "automatically for an arm whose parallel.strategy needs a process "
            "group -- ask for `train`. `audit` takes its config positionally and "
            "already runs as the per-task pre-flight; `predict` takes "
            "--model/--input, so use `infer` for config-driven inference."
        )

    options = verb_option_strings(verb)
    override = next((a for a in _verb_actions(verb) if "--override" in a.option_strings), None)
    # A re-grade-only -O (infer's) refuses the array's routing overrides, so it does not count.
    if overrides and (override is None or getattr(override, REGRADE_ONLY_ATTR, False)):
        return (
            f"verb {verb!r} takes no --override, so the config overrides this "
            "submission carries (-O / TRAIN_ITERS / --output-base) cannot be "
            "applied to it. Drop them, or run a verb that accepts them (train, "
            "sanity_check, experiment)."
        )
    if resume and "--resume" not in options:
        return (
            f"verb {verb!r} takes no --resume, so RESUME=1 / --prod cannot be "
            "honoured. Drop the resume knob, or run `train`."
        )
    return None


def _override_keys(override_args: list[str]) -> list[str]:
    """Extract the dotted keys from a flat ``["--override", "k=v", ...]`` list."""
    return [a.split("=", 1)[0] for a in override_args if a != "--override"]


def _keys_overlap(a: str, b: str) -> bool:
    """Whether writing dotted key ``a`` and ``b`` touches the same node (equal, or one a parent)."""
    return a == b or a.startswith(f"{b}.") or b.startswith(f"{a}.")


def fresh_start_refusal(
    config: str | Path, overrides: list[str], *, restart_count: int
) -> str | None:
    """Why an explicit fresh start (``RESUME=0``) may not begin, or ``None`` when it may.

    A run directory that already holds checkpoints would mix two runs: the new one
    starts at iteration 0 while a later ``--resume if-present`` or best-checkpoint
    selection picks the old files up. Nothing is deleted here; the operator moves them.
    A link Slurm restarted (``SLURM_RESTART_COUNT`` > 0) is the same job writing over
    its own first attempt, so it is not refused.
    """
    if restart_count > 0:
        return None
    declared = [a.split("=", 1)[1] for a in overrides if a.startswith("training.output_dir=")]
    if declared:
        run_dir = declared[-1]
    else:
        cfg = _read_arm(config)
        run_dir = (cfg.get("training") or {}).get("output_dir")
    if not run_dir:
        return None
    held = CheckpointLayout.for_run(run_dir).entries()
    if not held:
        return None
    return (
        f"FATAL: RESUME=0 asks for a fresh start, but {run_dir} already holds "
        f"{len(held)} checkpoint file(s) under {CheckpointLayout.for_run(run_dir).directory}. "
        "Move or delete them, point the arm at a new training.output_dir, or resume "
        "with RESUME=1. Nothing was started and nothing was removed."
    )


def slurm_restart_count() -> int:
    """How many times Slurm restarted this job; 0 on a first run or outside Slurm."""
    raw = os.environ.get("SLURM_RESTART_COUNT", "")
    return int(raw) if raw.isdigit() else 0


def _dispatch(
    *,
    manifest: str,
    index: int,
    train_iters: int | None,
    resume: bool | None,
    no_audit: bool,
    dispatch_dir: str,
    dry_run: bool,
    prod: bool = False,
    output_base: str | None = None,
    nproc_per_node: int = 1,
    overrides_file: str | None = None,
    verb: str = "train",
    verb_args_file: str | None = None,
    requeue_resumes: bool = False,
    inference_checkpoints: str | None = None,
    profile_run_dirs: str | None = None,
) -> int:
    # --prod runs the actual experiment (FULL config max_iterations). A smoke cap
    # (--train-iters) is the opposite intent, so combining them is a contradiction
    # — fail loud rather than silently let one win (CLAUDE.md #9/#15).
    if prod and train_iters is not None:
        print(
            "FATAL: --prod is mutually exclusive with --train-iters "
            f"(got --train-iters={train_iters}). --prod runs the FULL config "
            "max_iterations (the actual experiment); drop the smoke cap to run "
            "production.",
            file=sys.stderr,
        )
        return 2

    if requeue_resumes and resume is not False:
        print(
            "FATAL: --requeue-resumes is only valid with --resume-off "
            f"(resume={resume!r}); it exempts a FRESH first link from the "
            "no-resume yield refusal and means nothing otherwise.",
            file=sys.stderr,
        )
        return 2

    if inference_checkpoints is not None and (
        prod or train_iters is not None or resume is not None or output_base is None or verb != "train"
    ):
        print(
            "FATAL: --inference-checkpoints grades one checkpoint per task: it needs --output-base "
            "and the `train` verb, and excludes --prod, --train-iters, --resume and --resume-off.",
            file=sys.stderr,
        )
        return 2

    if profile_run_dirs is not None and (
        prod or train_iters is not None or resume is not None or output_base is not None
        or verb != "profile"
    ):
        print(
            "FATAL: --profile-run-dirs files one profile per task under its arm's run dir: it "
            "needs the `profile` verb and excludes --prod, --train-iters, --resume, --resume-off "
            "and --output-base.",
            file=sys.stderr,
        )
        return 2

    # The verb decides whether the knobs above can be spelled at all, so it is
    # settled before the manifest is even read: an impossible plan is the same
    # refusal on every task and costs nothing to report first.
    plan_error = validate_verb_plan(
        verb,
        # resume is tri-state: `None` (unset) is where --prod's wall-clock chaining
        # applies, so the verb must accept --resume in that case. An explicit
        # `False` (RESUME=0) means "start fresh" and spells no --resume at all, so
        # it must NOT drag the resume verb check with it.
        # A fresh first link whose requeued links resume needs a verb that
        # takes --resume just as much as a chaining one does.
        resume=(resume if resume is not None else prod) or requeue_resumes,
        overrides=train_iters is not None
        or output_base is not None
        or overrides_file is not None,
    )
    if plan_error is not None:
        print(f"FATAL: {plan_error}", file=sys.stderr)
        return 2

    # An explicit --resume-off; the derived `resume = False` of an inference pass or a
    # parameter-free arm below is not a request to start a run fresh.
    fresh_requested = resume is False and inference_checkpoints is None

    verb_args = read_verb_args_file(verb_args_file) if verb_args_file else []

    try:
        config = resolve_manifest_config(manifest, index)
    except IndexError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 1

    inference_ckpt: str | None = None
    if inference_checkpoints is not None:
        try:
            inference_ckpt = checkpoint_for_task(inference_checkpoints, index)
        except (IndexError, OSError) as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 1
        verb_args = [*verb_args, *inference_verb_args(inference_ckpt)]
        resume = False  # the explicit --resume above is the only one

    if profile_run_dirs is not None:
        try:
            run_dir = checkpoint_for_task(profile_run_dirs, index, what="run dir")
        except (IndexError, OSError) as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 1
        verb_args = [*verb_args, "--output-dir", run_dir]
        print(f"[PROFILE] filing under {run_dir}/profile")

    name = Path(config).stem
    print(f"[manifest_dispatch] task {index}: {config}")
    # Every link checks, a requeued one included: the YAML and src/ are read live (#2662).
    try:
        snapshot = verify_snapshot(manifest, config, allow_drift=allow_drift_requested())
    except (DispatchSnapshotError, ValueError) as exc:
        print(f"FATAL: [SNAPSHOT] {exc}", file=sys.stderr)
        return 2
    report_snapshot(snapshot)
    producers = smoke_producers(manifest) if train_iters is not None else {}
    skipped = _skip_for_missing_smoke_upstream(config, train_iters, verb, producers)
    if skipped is not None:
        print(skipped, file=sys.stderr)
        return 0
    print(f"[VERB] spectramr {verb}" + (f" {' '.join(verb_args)}" if verb_args else ""))
    # Run-mode provenance (stamped into the SLURM .out — #15): make the
    # smoke-vs-production decision explicit and auditable, not inferred from the
    # absence of a cap.
    if prod:
        print("[MODE] PROD — actual experiment: full config max_iterations, no smoke cap")
        # A production arm does not fit in one 96 h allocation, so a production
        # run is a CHAIN by definition and every link must continue the last.
        # Without this a yielded task requeues, starts from iteration 0, yields
        # again, and burns the allocation forever without ever finishing.
        #
        # `resume` is tri-state, not a switch: None is "unset" — where PROD's
        # chaining applies; True is "resume"; False is "start fresh", an
        # EXPLICIT intent PROD must not silently override (CLAUDE.md #3/#8).
        # An array that wants to restart an arm from iteration 0 spells RESUME=0
        # (-> --resume-off); a bare `--prod` keeps the legacy chaining behaviour.
        if resume is None:
            print("[MODE] PROD implies --resume if-present (wall-clock chaining)")
            resume = True
        elif resume is False and not requeue_resumes:
            print(
                "[MODE] RESUME=0 overrides PROD: starting FRESH at iteration 0 "
                "(no --resume); a mid-run yield will be reported, not requeued."
            )
    elif train_iters is not None:
        print(f"[MODE] SMOKE — capped at TRAIN_ITERS={train_iters}")
    else:
        print("[MODE] default — full config max_iterations (no --prod, no smoke cap)")

    if requeue_resumes:
        print(
            "[MODE] FRESH first link: starting at iteration 0 (no --resume); a "
            "wall-clock yield is requeued and the requeued link resumes."
        )

    if not Path(config).is_file():
        print(f"FATAL: config file missing: {config}", file=sys.stderr)
        return 1

    overrides: list[str] = []
    if train_iters is not None:
        overrides, messages = compute_iter_cap_overrides(config, train_iters)
        for msg in messages:
            print(msg)

    # Route output into the campaign tree (campaign array mode). Appended after
    # any smoke-cap overrides so both land; absent (None) leaves the config's own
    # output_dir untouched (standalone array dispatcher path).
    user_overrides = read_overrides_file(overrides_file) if overrides_file is not None else []
    # A reverse-loop or -O override keys the pass's directory, read back from the lines it applies.
    reverse_key = reverse_override_from_lines(user_overrides)
    pass_overrides = user_overrides_from_lines(user_overrides)
    if output_base is not None:
        if inference_ckpt is not None:
            # Identity paths rebase from the frozen config the pass runs under, not the YAML.
            try:
                frozen, frozen_artifact = regrade_declared(inference_ckpt)
            except (OSError, ValueError) as exc:
                print(f"FATAL: {exc}", file=sys.stderr)
                return 1
            out_override = _run_dir_overrides(
                inference_run_dir(output_base, config, *reverse_key, pass_overrides), frozen
            )
        else:
            out_override = output_dir_override(output_base, config)
        overrides += out_override
        print(f"[OUTPUT] routing into {out_override[1].split('=', 1)[1]}")
    elif train_iters is not None:
        try:
            out_override = smoke_output_overrides(config, producers)
        except ValueError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 2
        overrides += out_override
        print(f"[OUTPUT] SMOKE kept apart from the arm's runs: {out_override[1].split('=', 1)[1]}")

    # The caller's explicit -O list lands last. A key already set by the smoke
    # cap is a contradiction of intent, not a precedence question, so it is
    # refused the way --prod/--train-iters is rather than resolved silently.
    if overrides_file is not None:
        clash = sorted(
            {
                user
                for user in _override_keys(user_overrides)
                for set_key in _override_keys(overrides)
                if _keys_overlap(user, set_key)
            }
        )
        if clash:
            print(
                f"FATAL: --overrides-file sets {', '.join(clash)}, which overlaps a key the "
                "smoke cap or the output routing already set. Drop --train-iters and set "
                "every key explicitly, or drop those keys from the overrides file.",
                file=sys.stderr,
            )
            return 2
        overrides += user_overrides
        print(f"[OVERRIDE] {len(user_overrides) // 2} from {overrides_file}")

    strategy = read_parallel_strategy(config)
    # Only `train` can run under a process group; every other verb is single-process.
    is_train = verb == "train"

    if fresh_requested and is_train:
        refusal = fresh_start_refusal(config, overrides, restart_count=slurm_restart_count())
        if refusal is not None:
            print(refusal, file=sys.stderr)
            return 2

    # A parameter-free arm is graded, not trained: `train` raises without --validate-only
    # and has no checkpoint to resume, so both are decided here, per arm, in the array.
    parameter_free = False
    if is_train:
        try:
            parameter_free = declares_parameter_free_arm(config)
        except ImportError as exc:
            if not dry_run:
                raise
            print(
                f"[DRYRUN] model registry unavailable ({exc.name} not importable); whether "
                "this arm is parameter-free is resolved in the real run."
            )
    if parameter_free:
        print(
            "[PARAMETER-FREE] the model declares parameter_free -> --validate-only, "
            "no --resume (nothing to train, no checkpoint to resume)"
        )
        if "--validate-only" not in verb_args:
            verb_args = [*verb_args, "--validate-only"]
        resume = False

    if inference_ckpt is not None:
        inference_out = inference_run_dir(output_base, config, *reverse_key, pass_overrides)
        print(f"[INFERENCE] grading {inference_ckpt} -> {inference_out}")
        if not dry_run:
            write_source(
                inference_out,
                checkpoint=inference_ckpt,
                config=config,
                settings=str(frozen_artifact),
                reverse_mode=reverse_key[0],
                reverse_observed_input=reverse_key[1],
                overrides=pass_overrides,
            )

    if dry_run:
        print(f"[DRYRUN] would audit + {verb}: {config}")
        print(f"[DRYRUN] declared parallel.strategy={strategy!r}")
        if overrides:
            print(f"[DRYRUN] train overrides: {' '.join(overrides)}")
        # The predicate is the registry's, and the registry needs torch. The dry
        # run is documented to work on a torch-less interpreter, so say which of
        # the two happened rather than inferring a verb (non-negotiable 18).
        try:
            distributed = requires_process_group(strategy)
        except ImportError as exc:
            print(
                f"[DRYRUN] parallel-strategy registry unavailable ({exc.name} not "
                "importable); the launch verb is resolved in the real run, after "
                "the venv is active."
            )
        else:
            argv = build_launch_argv(
                config,
                overrides,
                resume,
                distributed=distributed and is_train,
                nproc_per_node=nproc_per_node,
                master_port=resolve_rendezvous_port(),
                verb=verb,
                verb_args=verb_args,
            )
            print(f"[DRYRUN] launch: {' '.join(argv)}")
        return 0

    py = [sys.executable, "-m", "spectramr.cli"]

    if not no_audit:
        Path(dispatch_dir).mkdir(parents=True, exist_ok=True)
        audit_json = Path(dispatch_dir) / f"audit_{name}_{index}.json"
        # A training task trains the YAML plus the campaign's overrides, so the audit grades
        # both. An inference pass runs the frozen config instead; its -O lines are not a
        # change to the arm YAML the audit reads, so they stay off it.
        audited = user_overrides if inference_ckpt is None else []
        audit_argv = [*py, "audit", config, "--strict", *audited]
        print(f"[AUDIT] spectramr.cli audit {config} --strict {' '.join(audited)}".rstrip())
        with audit_json.open("w") as fh:
            audit_rc = subprocess.run(audit_argv, stdout=fh).returncode
        if audit_rc != 0:
            print(
                f"AUDIT FAILED for {name} - skipping train (see {audit_json})",
                file=sys.stderr,
            )
            return 2
        print("[AUDIT] passed")

    # The upgrade is train-only: `parallel.strategy` describes how the arm
    # TRAINS, and inference or a sweep verb running single-process under it is
    # correct rather than a downgrade. Said out loud so a log reader is not left
    # inferring why a deepspeed arm ran without torchrun.
    needs_group = requires_process_group(strategy)
    distributed = needs_group and is_train
    if distributed:
        print(
            f"[PARALLEL] parallel.strategy={strategy!r} requires a process group "
            f"-> torchrun --nproc_per_node={nproc_per_node}, verb 'train-distributed'"
        )
    elif needs_group:
        print(
            f"[PARALLEL] parallel.strategy={strategy!r} needs a process group to "
            f"TRAIN; verb {verb!r} is single-process and runs as declared"
        )
    else:
        print(f"[PARALLEL] parallel.strategy={strategy!r} -> single-process {verb!r}")

    argv = build_launch_argv(
        config,
        overrides,
        resume,
        distributed=distributed,
        nproc_per_node=nproc_per_node,
        master_port=resolve_rendezvous_port(),
        verb=verb,
        verb_args=verb_args,
    )
    # Name the marker and hand the location to the run, so both sides agree by
    # construction rather than by two derivations that must be kept in step.
    marker = yield_marker_path(dispatch_dir, name, index)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    os.environ[SPECTRAMR_WALL_CLOCK_MARKER] = str(marker)
    verdict = Path(dispatch_dir) / f"snapshot_{name}_{index}.json"
    verdict.write_text(json.dumps(snapshot, indent=2) + "\n")
    os.environ[SPECTRAMR_DISPATCH_SNAPSHOT_RECORD] = str(verdict)

    if is_train:
        print(f"[TRAIN] {' '.join(argv)}")
    else:
        print(f"[LAUNCH] {verb}: {' '.join(argv)}")
    train_rc = subprocess.run(argv).returncode

    if not marker.is_file():
        return train_rc

    # A genuine yield has every rank exit 0: the decision is collective and the loop
    # saves and returns. The marker is rank-0-only, so a nonzero exit WITH a marker is a
    # crash after it was written (teardown, or a peer rank dying). Requeueing that as a
    # successful yield would restart a broken run indefinitely.
    if train_rc != 0:
        print(
            f"FATAL: {name} left a wall-clock yield marker but exited {train_rc}, so it "
            "did not yield cleanly. Not requeueing; the checkpoint on disk is the last "
            "good state.",
            file=sys.stderr,
        )
        return train_rc

    # A wall-clock yield is a SUCCESSFUL partial run: the loop saved and stopped
    # on purpose, so the task is requeued to pick up where it left off.
    #
    # Except when the launch carried no --resume. The requeued task would then
    # re-run this same command, start at iteration 0, yield at the next wall and
    # repeat -- an allocation burned forever without ever passing 96 h of
    # training. Refuse loudly instead; the checkpoint on disk is still good.
    # The fresh first link of a campaign chain is exempt: its script spells
    # --resume on every requeued link, so the requeue continues, not restarts.
    if not resume and not requeue_resumes:
        print(
            f"FATAL: {name} yielded at the wall clock but was launched WITHOUT "
            "resume, so requeueing it would restart it from iteration 0 and loop "
            "forever. Not requeueing. Resubmit with RESUME=1 (or --prod, which "
            "implies it) to continue from the checkpoint just written.",
            file=sys.stderr,
        )
        return 1
    return 0 if requeue_this_task(marker) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="manifest_dispatch",
        description="Resolve + audit + train one experiment from a SLURM array manifest.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Newline-separated config list. Required unless --check-plan.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="0-based array task index. Required unless --check-plan.",
    )
    parser.add_argument(
        "--verb",
        default="train",
        help=(
            "Pipeline verb to run on every arm (default: train). Must accept the "
            "config as a --config flag -- see launch.PIPELINE_VERBS."
        ),
    )
    parser.add_argument(
        "--verb-args-file",
        default=None,
        help=(
            "File of trailing args for the verb, one argv element per line, "
            "appended last so they win. Frozen at submit time; a file rather "
            "than an env var because sbatch --export splits on commas."
        ),
    )
    parser.add_argument(
        "--order-manifest",
        default=None,
        metavar="MANIFEST",
        help="Rewrite MANIFEST in place so each arm follows the arm whose output it reads.",
    )
    parser.add_argument(
        "--split-manifest",
        nargs=2,
        default=None,
        metavar=("MANIFEST", "OUTDIR"),
        help="Write OUTDIR/level<k>.txt per dependency level and print each path, level 0 first.",
    )
    parser.add_argument(
        "--check-plan",
        action="store_true",
        help=(
            "Validate the verb against the knobs given (--resume / --prod / "
            "--train-iters / --overrides-file) and exit, without a manifest. The "
            "submit wrapper runs this before sizing the array so an impossible "
            "plan costs one line instead of one failing task per arm."
        ),
    )
    parser.add_argument(
        "--train-iters",
        type=int,
        default=None,
        help="Smoke cap on BOTH training.max_iterations and validation.schedule.interval_steps.",
    )
    parser.add_argument(
        "--prod",
        action="store_true",
        help=(
            "Run the actual experiment: the FULL config max_iterations with no "
            "smoke cap. Mutually exclusive with --train-iters (errors if both given)."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append --resume if-present (RESUME=1).",
    )
    parser.add_argument(
        "--resume-off",
        action="store_true",
        help=(
            "Start every arm fresh at iteration 0 (RESUME=0): spells NO --resume, "
            "and overrides --prod's implied wall-clock chaining."
        ),
    )
    parser.add_argument(
        "--requeue-resumes",
        action="store_true",
        help=(
            "Only with --resume-off: the submitting script resumes on requeued "
            "links, so a wall-clock yield of this fresh first link is requeued "
            "rather than refused (campaign submit --fresh)."
        ),
    )
    parser.add_argument("--no-audit", action="store_true", help="Skip the audit pre-flight.")
    parser.add_argument("--dispatch-dir", default=_DEFAULT_DISPATCH_DIR)
    parser.add_argument(
        "--output-base",
        default=None,
        help=(
            "Route this task's training.output_dir to <output-base>/<config-stem> "
            "(campaign array mode). Default None keeps the config's own output_dir."
        ),
    )
    parser.add_argument(
        "--inference-checkpoints",
        default=None,
        help=(
            "Frozen file, one checkpoint per manifest line: each task grades its line once "
            "(`train --validate-only --resume <line>`) into <output-base>/<stem>/inference "
            "(`campaign infer`). Needs --output-base."
        ),
    )
    parser.add_argument(
        "--profile-run-dirs",
        default=None,
        help=(
            "Frozen file, one arm run dir per manifest line: each task runs `profile "
            "--output-dir <line>`, filing under <line>/profile (`campaign profile`)."
        ),
    )
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=1,
        help=(
            "Ranks to fork for an arm whose parallel.strategy needs a process "
            "group. This is the per-task GPU grant (the .sbatch passes the "
            "derived GPUS_PER_NODE); single-process arms ignore it."
        ),
    )
    parser.add_argument(
        "--overrides-file",
        default=None,
        help=(
            "File of key=value config overrides, one per line, applied to every "
            "task. Frozen at submit time; a file rather than an env var because "
            "sbatch --export splits on commas."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved config + planned cap/command, then exit 0 (no torch).",
    )
    args = parser.parse_args(argv)

    # `--resume` and `--resume-off` are opposing intents spelled as two flags, so
    # argparse cannot catch the collision: refuse it rather than let one win by
    # order. resume is tri-state downstream: None = unset, True = resume,
    # False = start fresh.
    if args.resume and args.resume_off:
        parser.error("--resume and --resume-off are mutually exclusive")
    resume = False if args.resume_off else (None if not args.resume else True)
    # The promise only means something for a fresh launch: under resume a yield
    # already requeues, so accepting it elsewhere would advertise an inert knob.
    if args.requeue_resumes and not args.resume_off:
        parser.error("--requeue-resumes is only valid with --resume-off")

    if args.split_manifest is not None:
        source, outdir = (Path(p) for p in args.split_manifest)
        entries = manifest_entries(source)
        try:
            levels = manifest_levels(entries)
        except ValueError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 2
        (outdir / FULL_MANIFEST_NAME).write_text("".join(f"{c}\n" for c in entries))
        for k, arms in enumerate(lvl for lvl in levels if lvl):
            path = outdir / f"level{k}.txt"
            path.write_text("".join(f"{c}\n" for c in arms))
            print(path)
        return 0

    if args.order_manifest is not None:
        manifest_file = Path(args.order_manifest)
        configs = manifest_entries(manifest_file)
        try:
            ordered = order_upstream_first(configs)
        except ValueError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 2
        manifest_file.write_text("".join(f"{c}\n" for c in ordered))
        print(f"[ORDER] {len(ordered)} arm(s); upstream arms first")
        return 0

    if args.check_plan:
        error = validate_verb_plan(
            args.verb,
            resume=(resume if resume is not None else args.prod) or args.requeue_resumes,
            overrides=args.train_iters is not None
            or args.output_base is not None
            or args.overrides_file is not None,
        )
        if error is not None:
            print(f"FATAL: {error}", file=sys.stderr)
            return 2
        print(f"[VERB] spectramr {args.verb}: plan accepted")
        return 0

    if args.manifest is None or args.index is None:
        parser.error(
            "--manifest and --index are required to dispatch a task "
            "(pass --check-plan to validate a verb on its own)"
        )

    return _dispatch(
        manifest=args.manifest,
        index=args.index,
        overrides_file=args.overrides_file,
        train_iters=args.train_iters,
        resume=resume,
        no_audit=args.no_audit,
        dispatch_dir=args.dispatch_dir,
        dry_run=args.dry_run,
        prod=args.prod,
        output_base=args.output_base,
        nproc_per_node=args.nproc_per_node,
        verb=args.verb,
        verb_args_file=args.verb_args_file,
        requeue_resumes=args.requeue_resumes,
        inference_checkpoints=args.inference_checkpoints,
        profile_run_dirs=args.profile_run_dirs,
    )


if __name__ == "__main__":  # pragma: no cover - module CLI entry
    raise SystemExit(main())
