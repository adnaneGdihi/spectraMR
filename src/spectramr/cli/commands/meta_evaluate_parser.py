"""The leading arguments of ``spectramr meta-evaluate`` (inputs through ``--device``)."""

import argparse
from pathlib import Path

from spectramr.cli.commands import meta_evaluate_flags
from spectramr.cli.commands.meta_evaluate import meta_evaluate
from spectramr.cli.commands.meta_evaluate_support import _damage_yardsticks_arg


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Meta-evaluation command (CDSCR / LGDR / SFA / ESD / FSPD).
    meta_parser = subparsers.add_parser(
        "meta-evaluate",
        help="Rank a metric set with the five-method meta-evaluation framework.",
    )
    meta_parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Directory of .pt clean references OR M4Raw multi-coil .h5 files "
        "(filename: <subject>_<contrast><rep>.h5). For H5 input, pseudo-GT "
        "is synthesized per (subject, contrast) group — see "
        "scripts/sim2rank/ground_truth.py. Omit for synthetic-phantom smoke mode.",
    )
    meta_parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="Metric names from the registry; defaults to a short curated list.",
    )
    meta_parser.add_argument(
        "--severities",
        type=int,
        default=8,
        help="Severity grid size per degradation family.",
    )
    meta_parser.add_argument(
        "--severity-axes",
        type=Path,
        default=None,
        dest="severity_axes",
        help="YAML of per-degradation physical severity ranges ({axes: {name: {start, end, "
        "schedule}}}). The Halton count stays global (--severities), so n_steps is rejected.",
    )
    meta_parser.add_argument(
        "--damage-yardsticks",
        type=_damage_yardsticks_arg,
        # A string default: argparse runs ``type`` on it at parse time, so building the
        # parser does not import the metrics package (torch, scipy, pandas).
        default="rel_l2,grad_l2",
        dest="damage_yardsticks",
        metavar="NAME[,NAME]",
        help="Comma list of neutral yardsticks measured per sample into severity['damage_<name>'] "
        "and stamped into degradation_provenance (default: rel_l2,grad_l2).",
    )
    meta_parser.add_argument(
        "--max-subjects",
        type=int,
        default=8,
        dest="max_subjects",
        help="Cap on number of distinct M4Raw subjects (multi-contrast: see --max-contrasts).",
    )
    meta_parser.add_argument(
        "--max-contrasts",
        type=int,
        default=3,
        dest="max_contrasts",
        help="Contrasts per subject for the H5 loader (default 3 = T1, T2, FLAIR). "
        "Ignored for .pt input.",
    )
    meta_parser.add_argument(
        "--contrasts",
        nargs="+",
        default=None,
        help="Contrasts to load, in order (e.g. T1 T2); each must be present. "
        "Default: the --max-contrasts most-populated.",
    )
    meta_parser.add_argument(
        "--dataset-kind",
        choices=("m4raw", "fastmri_brain"),
        default="m4raw",
        dest="dataset_kind",
        help="H5 grouping law: m4raw NEX-groups <subject>_<contrast><rep> repetitions; "
        "fastmri_brain keeps one file per exam (never averaged across exams).",
    )
    meta_parser.add_argument(
        "--allow-incomplete-subjects",
        action="store_true",
        dest="allow_incomplete_subjects",
        help="M4Raw: drop subjects lacking a requested contrast instead of raising; "
        "the dropped list is stamped in the summary's content_grid.",
    )
    meta_parser.add_argument(
        "--synthetic-n",
        type=int,
        default=4,
        dest="synthetic_n",
        help="Number of synthetic phantoms when --input is omitted (smoke mode).",
    )
    meta_parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto (default; CUDA if available else CPU), cpu, "
        "cuda, or cuda:<idx>. Explicit `cuda` raises if no GPU is visible "
        "rather than silently falling back to CPU.",
    )
    meta_evaluate_flags.add_flags(meta_parser)
    meta_parser.set_defaults(func=meta_evaluate)
