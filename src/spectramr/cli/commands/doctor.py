"""``spectramr doctor``: environment and wiring diagnostics."""

import argparse
from pathlib import Path


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Doctor command — environment / wiring diagnostics (cluster pre-flight).
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Print environment diagnostics (torch/CUDA, devices, cache/data roots, env knobs).",
    )
    doctor_parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help="Also validate this config loads against the schema.",
    )
    doctor_parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit non-zero if no CUDA device is visible (cluster pre-flight gate).",
    )
    doctor_parser.add_argument("--json", action="store_true", help="Emit diagnostics as JSON.")
    from spectramr.cli.diagnostics import run_doctor

    doctor_parser.set_defaults(func=run_doctor)
