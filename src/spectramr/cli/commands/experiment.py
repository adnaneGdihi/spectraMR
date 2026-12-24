"""``spectramr experiment``."""

import argparse
from pathlib import Path


def experiment(args: argparse.Namespace) -> int:
    """Run a managed experiment (directory mgmt + training) via main.py."""
    args.override = getattr(args, "override", None)
    args.seed = getattr(args, "seed", None)
    args.resume = getattr(args, "resume", None)
    from spectramr.main import experiment_command

    experiment_command(args)
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Experiment command (directory management + training)
    experiment_parser = subparsers.add_parser(
        "experiment", help="Run complete experiment with directory management"
    )
    experiment_parser.add_argument(
        "--config", "-c", required=True, type=Path, help="Path to config YAML"
    )
    experiment_parser.add_argument(
        "--experiment",
        "-e",
        required=True,
        type=str,
        help="Unique experiment identifier (directory name)",
    )
    experiment_parser.add_argument(
        "--max-epochs", type=int, default=100, help="Max epochs (default: 100)"
    )
    experiment_parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=10,
        help="Save checkpoint every N epochs (default: 10)",
    )
    experiment_parser.add_argument("--resume", type=Path, help="Resume from checkpoint (.pt path)")
    experiment_parser.add_argument("--device", "-d", default=None, help="Device (cuda/cpu/auto)")
    experiment_parser.add_argument("--seed", type=int, default=None, help="Random seed")
    experiment_parser.add_argument(
        "--override",
        "-O",
        action="append",
        metavar="KEY=VALUE",
        help="Override config values",
    )
    experiment_parser.set_defaults(func=experiment)
