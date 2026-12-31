#!/usr/bin/env python
"""Unified CLI Entry Point for spectraMR System.

This provides a single, platform-independent entry point for all operations.

Usage:
    python -m spectramr.cli train --config experiments/active/dummy_gan.yaml
    python -m spectramr.cli predict --config run.yaml --model checkpoints/best.safetensors --input data/test/
    python -m spectramr.cli benchmark --suite standard
    python -m spectramr.cli list-features --module all --format markdown
"""

import argparse
import logging
import os
import sys

from spectramr.cli import launch as launch_cmd
from spectramr.cli.commands import ablation as ablation_cmd
from spectramr.cli.commands import analyse as analyse_cmd
from spectramr.cli.commands import audit as audit_cmd
from spectramr.cli.commands import audit_pair as audit_pair_cmd
from spectramr.cli.commands import bench as bench_cmd
from spectramr.cli.commands import benchmark as benchmark_cmd
from spectramr.cli.commands import campaign as campaign_cmd
from spectramr.cli.commands import checkpoint_op as checkpoint_op_cmd
from spectramr.cli.commands import doctor as doctor_cmd
from spectramr.cli.commands import experiment as experiment_cmd
from spectramr.cli.commands import export as export_cmd
from spectramr.cli.commands import fit_scanner as fit_scanner_cmd
from spectramr.cli.commands import hpo_parser as hpo_parser_cmd
from spectramr.cli.commands import import_scans as import_scans_cmd
from spectramr.cli.commands import infer as infer_cmd
from spectramr.cli.commands import list_features as list_features_cmd
from spectramr.cli.commands import meta_evaluate_parser as meta_evaluate_parser_cmd
from spectramr.cli.commands import predict as predict_cmd
from spectramr.cli.commands import report_parser as report_parser_cmd
from spectramr.cli.commands import serve as serve_cmd
from spectramr.cli.commands import session_export as session_export_cmd
from spectramr.cli.commands import stress_test as stress_test_cmd
from spectramr.cli.commands import train as train_cmd
from spectramr.cli.commands import train_distributed as train_distributed_cmd
from spectramr.cli.commands import view as view_cmd
from spectramr.cli.startup_notice import emit_startup_notice

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the full ``spectramr`` argument parser (every subcommand).

    Extracted from :func:`main` so the parser can be built and introspected in
    tests WITHOUT executing a command — e.g. asserting that every ``launch
    --pipeline`` verb actually accepts the ``--config`` flag the launcher
    injects (``spectramr launch <cfg> --pipeline <verb>`` would otherwise fail at
    argparse time for a verb whose config is positional / absent).

    Kept deliberately torch-free: only argparse + stdlib and the lightweight
    ``attach_subparsers`` shims run here, so ``--help`` and argument-error
    paths never import torch or the model catalogue. The colored
    console-logging handler (which imports torch transitively) is installed by
    :func:`main` only once a real subcommand is dispatched. This function is
    also the seam the startup-budget regression test exercises.
    """
    parser = argparse.ArgumentParser(
        prog="spectramr",
        description="spectraMR: Medical Image Super-Resolution and Reconstruction",
    )
    from spectramr.cli.diagnostics import _version as _spectramr_version

    parser.add_argument(
        "--version",
        action="version",
        version=f"spectramr {_spectramr_version()}",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print full tracebacks on error (or set SPECTRAMR_DEBUG=1).",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        metavar="LEVEL",
        help="Log level for this run: debug, info, warning, error or critical. Beats "
        "SPECTRAMR_LOG_LEVEL and the config's logging.sinks.level.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor_cmd.attach_subparsers(subparsers)

    train_cmd.attach_subparsers(subparsers)

    ablation_cmd.attach_subparsers(subparsers)

    infer_cmd.attach_subparsers(subparsers)

    experiment_cmd.attach_subparsers(subparsers)

    train_distributed_cmd.attach_subparsers(subparsers)

    predict_cmd.attach_subparsers(subparsers)

    serve_cmd.attach_subparsers(subparsers)

    import_scans_cmd.attach_subparsers(subparsers)

    session_export_cmd.attach_subparsers(subparsers)
    fit_scanner_cmd.attach_subparsers(subparsers)

    view_cmd.attach_subparsers(subparsers)

    benchmark_cmd.attach_subparsers(subparsers)

    bench_cmd.attach_subparsers(subparsers)

    export_cmd.attach_subparsers(subparsers)

    list_features_cmd.attach_subparsers(subparsers)

    audit_cmd.attach_subparsers(subparsers)

    audit_pair_cmd.attach_subparsers(subparsers)

    campaign_cmd.attach_subparsers(subparsers)

    hpo_parser_cmd.attach_subparsers(subparsers)

    checkpoint_op_cmd.attach_subparsers(subparsers)

    analyse_cmd.attach_subparsers(subparsers)

    report_parser_cmd.attach_subparsers(subparsers)

    stress_test_cmd.attach_subparsers(subparsers)

    meta_evaluate_parser_cmd.attach_subparsers(subparsers)

    # ── audit_plan_novel.md subcommands (Ideas 2, 4, 7) ──
    # Wired here so ``--help`` shows audit-ksd / infer-protocol /
    # simulate-acquisition alongside the existing subcommands.
    try:
        from spectramr.cli.audit_plan_novel_cli import attach_subparsers as _attach_novel

        _attach_novel(subparsers)
    except ImportError as exc:  # pragma: no cover - import-time safety
        logger.warning("audit_plan_novel subcommands unavailable: %s", exc)
    # MRF §4 — design-mrf-sequence
    try:
        from spectramr.cli.design_mrf_sequence_cli import attach_subparsers as _attach_mrf

        _attach_mrf(subparsers)
    except ImportError as exc:  # pragma: no cover
        logger.warning("design-mrf-sequence subcommand unavailable: %s", exc)

    # ULF-PR-27 / V.4 — regulatory bundle CLI. Unlike the two attachments
    # above (which expose ``attach_subparsers(subparsers)``), regulatory.py
    # exposes ``add_arguments(parser)`` that mounts its own ``cmd`` sub-
    # subparser. So we first create the top-level ``regulatory`` parser
    # here and then hand it off.
    try:
        from spectramr.cli.regulatory import add_arguments as _attach_regulatory

        reg_parser = subparsers.add_parser(
            "regulatory",
            help="Regulatory bundle CLI (bundle / verify / status)",
        )
        _attach_regulatory(reg_parser)
    except ImportError as exc:  # pragma: no cover
        logger.warning("regulatory subcommand unavailable: %s", exc)

    launch_cmd.attach_subparsers(subparsers)

    # ``spectramr profile`` — run a pipeline verb under Scalene. Attached
    # unconditionally (no try/except ImportError like the optional siblings
    # above): profile_cli imports cleanly WITHOUT scalene present, and checks
    # for it at run time so a missing profiler raises an actionable error
    # instead of the verb silently vanishing from --help.
    from spectramr.cli.profile_cli_parser import attach_subparsers as _attach_profile

    _attach_profile(subparsers)

    from spectramr.cli.verify_run_cli import attach_subparsers as _attach_verify_run

    _attach_verify_run(subparsers)

    from spectramr.cli.model_card_cli import attach_subparsers as _attach_model_card

    _attach_model_card(subparsers)

    from spectramr.cli.bundle_cli import attach_subparsers as _attach_bundle

    _attach_bundle(subparsers)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv``). Passed so the
            in-process ``LocalBackend`` (``spectramr launch --where local``) can
            drive any verb without spawning a subprocess.
    """
    # NB: ``configure_entry`` is deferred to AFTER ``parse_args`` + the help guard below,
    # to keep the torch-free ``--help`` / usage-error path. See the startup-budget test.
    parser = build_parser()
    args = parser.parse_args(argv)
    # ``subparsers = ... required=True`` already enforces that a
    # subcommand is given, but a subcommand parser that forgets to call
    # ``set_defaults(func=...)`` would silently produce a Namespace
    # without ``args.func`` and crash with AttributeError. Fail loud
    # with a helpful exit code instead.
    if not hasattr(args, "func"):
        parser.print_help()
        return 1

    # A SIGTERM (scancel, the wall, torchrun tearing down a rank) must unwind the interpreter so
    # the DataLoader workers it started are stopped, not orphaned with their forkserver.
    from spectramr.core.process_shutdown import install_sigterm_exit

    install_sigterm_exit()

    # ``log_policy`` owns the console handler and the level (``--log-level`` >
    # ``SPECTRAMR_LOG_LEVEL`` > config), including the secondary-rank floor that keeps
    # a torchrun launch from logging every startup line N times. Deferred past
    # ``parse_args`` so ``--help`` / usage errors stay torch-free.
    from spectramr.infrastructure.logging.log_policy import configure_entry

    try:
        configure_entry(
            getattr(args, "log_level", None) or ("debug" if getattr(args, "debug", False) else None)
        )
    except ValueError as exc:
        parser.error(str(exc))

    # The dispatched command will (for heavy verbs) pull torch + the model
    # registry — tens of seconds cold. Signal that up front so the entry point
    # never looks frozen. Stderr-only + suppressible; see emit_startup_notice.
    emit_startup_notice(getattr(args, "command", None))

    # Top-level error boundary: a long cluster run should exit with a clean
    # message + meaningful code, not dump a raw traceback into the SLURM log.
    # Ctrl-C → 130 (conventional); handler ``sys.exit`` is preserved; any other
    # exception → concise error + exit 1 (full traceback only with -v / SPECTRAMR_DEBUG).
    verbose = bool(getattr(args, "verbose", False)) or bool(os.environ.get("SPECTRAMR_DEBUG"))
    cmd = getattr(args, "command", "?")
    try:
        return args.func(args)
    except KeyboardInterrupt:
        logger.warning("'%s' interrupted by user (Ctrl-C).", cmd)
        return 130
    except SystemExit:
        raise  # a handler asked to exit with a specific code — honour it
    except Exception as exc:
        if verbose:
            logger.exception("Command '%s' failed", cmd)
        else:
            logger.error("Command '%s' failed: %s", cmd, exc)
            logger.error("Re-run with -v / --verbose (or SPECTRAMR_DEBUG=1) for a full traceback.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
