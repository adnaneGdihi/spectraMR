"""``spectramr checkpoint-op run <yaml>`` (SPEC-LIFECYCLE-001 X3)."""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def checkpoint_op_run(args: argparse.Namespace) -> int:
    """Run the one checkpoint operation ``args.config`` declares; host-side once per run."""
    # Deferred: build_parser stays torch-free.
    from spectramr.infrastructure.checkpoint_ops.runner import run_operation

    result = run_operation(Path(args.config), sources=args.source, run_dir=args.run_dir)
    logger.info("[checkpoint-op] report: %s", result.report.model_dump(mode="json"))
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "checkpoint-op",
        help="Run an operation on checkpoints (ema_select, ...) and write a new checkpoint.",
    )
    verbs = parser.add_subparsers(dest="checkpoint_op_command", required=True)
    run = verbs.add_parser(
        "run",
        help="Run the operation a YAML declares.",
        description=(
            "Read the source checkpoints the YAML names, run its operation and write one new "
            "schema-2 checkpoint whose manifest records the operation and its parents."
        ),
    )
    run.add_argument("config", type=Path, help="Operation YAML (operation, sources, block, ...).")
    run.add_argument(
        "--source", type=Path, action="append", default=[], help="Replaces the YAML's sources (repeatable)."
    )
    run.add_argument(
        "--run-dir", type=Path, default=None, help="Write the output to <run-dir>/checkpoints/<source name>."
    )
    run.set_defaults(func=checkpoint_op_run)
