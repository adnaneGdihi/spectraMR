"""Unified launcher — ``spectramr launch`` and the in-process ``LocalBackend``.

``launch`` is the single front door over the execution-mode hypercube: it picks
a backend by ``--where`` (local / docker / apptainer / slurm), builds a
pipeline-agnostic :class:`SpectraMRInvocation` from ``--pipeline`` + ``--config``,
resolves a :class:`ResourceSpec`, and runs it. The existing dedicated commands
(``spectramr train``, ``sbatch …``, ``spectramr campaign submit``) all keep working
— ``launch`` is additive.

This lives in the ``cli`` layer (not ``infrastructure``) because the in-process
:class:`LocalBackend` calls into the CLI dispatch (``cli`` may import rightward;
``infrastructure`` may not import ``cli``/``pipelines``). The shell-out backends
(Docker/Apptainer/SLURM) are the pure infra ones in
:mod:`spectramr.infrastructure.execution`.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from spectramr.infrastructure.execution import (
    ApptainerBackend,
    DockerBackend,
    ExecutionBackend,
    ResourceSpec,
    RunHandle,
    SlurmBackend,
    SpectraMRInvocation,
    export_launch_env,
)
from spectramr.infrastructure.execution.process_group import DISTRIBUTED_TRAIN_VERB

logger = logging.getLogger(__name__)

#: Pipeline verbs ``launch`` can dispatch. ``launch`` injects the config as a
#: ``--config`` FLAG (``SpectraMRInvocation.to_cli_args`` → ``[verb, "--config",
#: cfg, *extra]``), so only verbs whose subparser accepts a ``--config`` flag
#: belong here. Deliberately EXCLUDED — each would fail at argparse time, so
#: advertising it is a CLI lie (pitfall #15). The membership is regression-
#: tested against the real parser in ``tests/unit/cli/test_launch.py``:
#:   * ``predict`` — takes ``--model``/``--input``, no ``--config`` (use
#:     ``infer``, which is the config-driven inference verb);
#:   * ``audit`` and ``hpo`` — take their file POSITIONALLY (``spectramr audit X.yaml``,
#:     ``spectramr hpo S.hpo.yaml``); submit hpo with ``sbatch --gpus=1 --wrap``;
#:   * ``report`` — drives an output dir via ``--exp-dir``, no ``--config``;
#:   * ``meta-evaluate`` — consumes a metric set / ``--input``, no ``--config``.
#: The verb's OTHER required args (``infer``'s ``--checkpoint``/``--input``,
#: ``experiment``'s ``--experiment``) are supplied
#: via the ``--`` passthrough (``SpectraMRInvocation.extra_args``).
PIPELINE_VERBS = (
    "train",
    "sanity_check",
    "infer",
    "ablation",
    "experiment",
    "profile",
)

WHERE_CHOICES = ("local", "docker", "apptainer", "slurm")
FANOUT_CHOICES = ("single", "campaign")


class LocalBackend:
    """Run the invocation in THIS process via the CLI dispatch.

    A process group is the exception: its ranks are separate processes, so it goes through
    ``torch.distributed.run`` in a subprocess.

    Reuses the full ``spectramr`` command dispatch in-process, so every verb
    (train/infer/…) runs through the same code path as the dedicated command.
    """

    name = "local"

    def run(
        self,
        invocation: SpectraMRInvocation,
        resources: ResourceSpec,
        *,
        dry_run: bool = False,
    ) -> RunHandle:
        argv = invocation.to_cli_args()
        if invocation.nproc_per_node is not None:
            from spectramr.cli.manifest_dispatch import resolve_rendezvous_port

            command = [sys.executable, *invocation.interpreter_args(resolve_rendezvous_port()), *argv]
            returncode = None if dry_run else subprocess.run(command, check=False).returncode
            return RunHandle(self.name, returncode=returncode, command=command)
        if dry_run:
            return RunHandle(self.name, command=["spectramr", *argv])
        # Lazy import: cli.app imports this module to register the subparser, so
        # importing app at module load would cycle.
        from spectramr.cli.app import main

        returncode = main(argv)
        return RunHandle(self.name, returncode=returncode, command=["spectramr", *argv])


_BACKENDS: dict[str, type] = {
    "local": LocalBackend,
    "docker": DockerBackend,
    "apptainer": ApptainerBackend,
    "slurm": SlurmBackend,
}


def resolve_backend(where: str) -> ExecutionBackend:
    """Resolve a ``--where`` value to a backend instance (raise on unknown)."""
    try:
        backend_cls = _BACKENDS[where]
    except KeyError:
        raise ValueError(f"Unknown --where '{where}'. Choose from {sorted(_BACKENDS)}.") from None
    return backend_cls()  # type: ignore[return-value]


def _run_dir_of(config: Path) -> Path:
    """Where the arm's runs write ``run_summary.json``."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.logging.sinks import resolve_run_dir

    return resolve_run_dir(TrainingSettings.from_yaml(str(config)))


def _resources_from_args(args: argparse.Namespace) -> ResourceSpec:
    """Build a ResourceSpec from CLI flags, omitting unset ones (use defaults)."""
    from spectramr.infrastructure.execution.cpu_request import resolve_cpus_per_task

    cpus = getattr(args, "cpus_per_task", None)
    if cpus is not None:
        # Only training writes a CPU profile, so another verb has no measurement of its own.
        trains = getattr(args, "pipeline", "train") == "train"
        cpus = resolve_cpus_per_task(
            cpus,
            lambda: [_run_dir_of(args.config)] if trains else [],
            gpus=getattr(args, "gpus", None) or 1,
            nodes=getattr(args, "nodes", None) or 1,
        )
    kwargs = {
        k: v
        for k, v in {
            "account": getattr(args, "account", None),
            "partition": getattr(args, "partition", None),
            "mem": getattr(args, "mem", None),
            "gpus": getattr(args, "gpus", None),
            "time": getattr(args, "time", None),
            "nodes": getattr(args, "nodes", None),
            "cpus_per_task": cpus,
        }.items()
        if v is not None
    }
    return ResourceSpec(**kwargs)


def _parallel_strategy(config: Path, extra: tuple[str, ...]) -> str:
    """The strategy the run will use: the last ``-O parallel.strategy=`` given, else the YAML's."""
    from spectramr.cli.manifest_dispatch import read_parallel_strategy
    from spectramr.cli.profile_preflight import extract_overrides

    for assignment in reversed(extract_overrides(list(extra))):
        key, _, value = assignment.partition("=")
        if key.strip() == "parallel.strategy":
            return value.strip().strip("'\"")
    return read_parallel_strategy(config)


def _build_invocation(args: argparse.Namespace, resources: ResourceSpec) -> SpectraMRInvocation:
    """The command to run; a training arm whose strategy needs a process group gets one rank per GPU."""
    from spectramr.cli.manifest_dispatch import requires_process_group

    extra = tuple(getattr(args, "extra", None) or ())
    config = str(args.config) if args.config else None
    if resources.nodes > 1:
        raise ValueError(
            f"--nodes {resources.nodes}: launch starts one node. For a multi-node run use "
            "scripts/training/train_distributed.sbatch."
        )
    strategy = _parallel_strategy(args.config, extra) if args.pipeline == "train" else "none"
    # Asking the registry imports the training stack, so the common answer skips it.
    if strategy != "none" and requires_process_group(strategy):
        # --gpus 0 means every visible GPU, which torchrun spells "gpu".
        ranks = resources.gpus or "gpu"
        return SpectraMRInvocation(DISTRIBUTED_TRAIN_VERB, config, extra, nproc_per_node=ranks)
    return SpectraMRInvocation(args.pipeline, config, extra)


def _print_dry_run(handle: RunHandle) -> None:
    """Print what a dry run *would* execute (command or sbatch script)."""
    if handle.script:
        print(handle.script)
    elif handle.command:
        print(" ".join(handle.command))


def launch(args: argparse.Namespace) -> int:
    """``spectramr launch`` entry point."""
    if args.fanout == "campaign":
        return _launch_campaign(args)

    resources = _resources_from_args(args)
    invocation = _build_invocation(args, resources)
    backend = resolve_backend(args.where)

    # Hand the resolved backend + resources to the child run via SPECTRAMR_LAUNCH_*
    # so its run_summary.json records what it ran under (pitfall #15c). Done
    # before backend.run so the in-process / SLURM / container paths all inherit
    # or forward it (and a --dry-run shows the forwarded --env in the command).
    export_launch_env(args.where, resources)

    logger.info(
        "launch: pipeline=%s where=%s fanout=single%s",
        args.pipeline,
        args.where,
        " (dry-run)" if args.dry_run else "",
    )
    handle = backend.run(invocation, resources, dry_run=args.dry_run)
    if args.dry_run:
        _print_dry_run(handle)
        return 0
    return handle.returncode or 0


def _launch_campaign(args: argparse.Namespace) -> int:
    """Delegate ``--fanout campaign`` to the campaign submitter with ``--where``.

    SLURM (default) submits each arm as an sbatch job; ``docker`` / ``apptainer``
    run each arm in a container (synchronously, parallel-mode campaigns only).
    ``local`` is not supported for campaigns (the in-process backend can't drive a
    multi-arm campaign) and fails loudly rather than silently degrading (#9).
    """
    if args.where == "local":
        raise NotImplementedError(
            "--fanout campaign does not support --where local; use --where "
            "slurm/docker/apptainer, or run a single config with `spectramr train`."
        )
    from spectramr.cli.app import main

    argv = ["campaign", "submit", str(args.config), "--where", args.where]
    if args.dry_run:
        argv.append("--dry-run")
    return main(argv)


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Unified launcher (WS-D): run any pipeline anywhere. Additive — the
    # dedicated commands (train / campaign submit / sbatch) keep working.
    launch_parser = subparsers.add_parser(
        "launch",
        help="Unified launcher: run any pipeline (train/infer/…) anywhere "
        "(local/docker/apptainer/slurm), single or campaign.",
    )
    launch_parser.add_argument(
        "config",
        type=Path,
        help="Training config YAML (or a campaign manifest with --fanout campaign).",
    )
    launch_parser.add_argument("--pipeline", default="train", choices=PIPELINE_VERBS)
    launch_parser.add_argument("--where", default="local", choices=WHERE_CHOICES)
    launch_parser.add_argument("--fanout", default="single", choices=FANOUT_CHOICES)
    launch_parser.add_argument("--account", default=None, help="SLURM account.")
    launch_parser.add_argument("--partition", default=None, help="SLURM partition.")
    launch_parser.add_argument("--mem", default=None, help="Memory (e.g. 64G).")
    launch_parser.add_argument("--gpus", type=int, default=None, help="GPUs to request.")
    launch_parser.add_argument(
        "--cpus-per-task",
        default=None,
        help="Cores to request, or 'auto': what the arm's last run measured (run_summary.json).",
    )
    launch_parser.add_argument("--time", default=None, help="Wall-clock limit (HH:MM:SS).")
    launch_parser.add_argument("--nodes", type=int, default=None, help="Only 1 is accepted; multi-node runs use train_distributed.sbatch.")
    launch_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command / sbatch script that would run, without executing.",
    )
    launch_parser.add_argument(
        "extra",
        nargs="*",
        help="Passthrough args for the verb after a '--' separator "
        "(e.g. ... -- --checkpoint best.safetensors --input d/ --output o/ for infer).",
    )
    launch_parser.set_defaults(func=launch)
