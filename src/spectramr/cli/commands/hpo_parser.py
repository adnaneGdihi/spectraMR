"""The ``spectramr hpo`` argument parser."""

import argparse
from pathlib import Path

from spectramr.cli.commands.hpo import hpo_cmd


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "hpo",
        help="Run a hyperparameter study from a study file (docs/hpo_guide.md).",
        description=(
            "Run the Optuna study a study file describes. The file names a base arm, the "
            "objective(s), the parameters to search and the run controls."
        ),
    )
    p.add_argument(
        "study", type=Path, help="Study file (experiments/hpo/<paradigm>/<name>.hpo.yaml)."
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Load, resolve and validate the study, print the searched space, run no trial.",
    )
    p.add_argument(
        "--export-best",
        type=Path,
        default=None,
        metavar="DEST",
        help="Write the chosen trial of a finished study as a new arm DEST (under experiments/inprogress/); run no trial.",
    )
    p.add_argument(
        "--write-pilot",
        type=Path,
        default=None,
        metavar="DEST",
        help="Write the fidelity pilot (rank correlation of early steps vs the final metric) of a finished `pruner: none` study to DEST; run no trial.",
    )
    p.add_argument(
        "--trial",
        type=int,
        default=None,
        help="With --export-best, export this COMPLETE trial instead of the best one.",
    )
    p.add_argument("--num-trials", type=int, default=None, help="Override the study's num_trials.")
    p.add_argument("--timeout-hours", type=float, default=None, help="Override timeout_hours.")
    p.add_argument("--output-dir", type=str, default=None, help="Override output_dir.")
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override run.seeds.hpo_study of the base arm (the study seed).",
    )
    p.set_defaults(func=hpo_cmd)
