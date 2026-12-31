"""``spectramr stress-test``."""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def stress_test(args: argparse.Namespace) -> int:
    """Score one checkpoint over the simulated conditions of a scanners file."""
    from spectramr.pipelines.stress_test import run_stress_test

    try:
        result = run_stress_test(
            args.checkpoint,
            args.scanners,
            args.output,
            axes=args.axes.split(",") if args.axes else None,
            device=args.device,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    logger.info("[stress-test] SIMULATED results in %s", result["table"])
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "stress-test",
        help="Score a trained image model over fields, sequences, noise and errors (SIMULATED)",
    )
    parser.add_argument("--checkpoint", "-ckpt", required=True, type=Path, help="Model checkpoint")
    parser.add_argument(
        "--scanners", required=True, type=Path, help="YAML of patients, nominal scan and axes"
    )
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output directory")
    parser.add_argument("--axes", help="Comma-separated axes of the file; default: all")
    parser.add_argument("--device", default=None, help="cuda/cuda:N/cpu; default: the arm's")
    parser.set_defaults(func=stress_test)
