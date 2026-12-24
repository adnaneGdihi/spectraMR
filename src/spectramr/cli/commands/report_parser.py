"""The ``spectramr report`` argument parser."""

import argparse
from pathlib import Path

from spectramr.cli.commands.report import report


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # ── report ──────────────────────────────────────────────────────────
    report_parser = subparsers.add_parser(
        "report",
        help=(
            "Generate canonical figures + tables for an experiment output dir "
            "(same pipeline as the end-of-training reporting hook)."
        ),
    )
    report_parser.add_argument(
        "--exp-dir",
        "-e",
        default=None,
        type=Path,
        help="Experiment output directory (containing logs/training_metrics.csv), "
        "or a cohort root when --recursive is given. Required except with --contrasts.",
    )
    report_parser.add_argument(
        "--recursive",
        "-r",
        "--all",
        dest="recursive",
        action="store_true",
        help="Treat --exp-dir as a cohort root: discover every run beneath it, "
        "report each, and write a linking index.html dashboard.",
    )
    report_parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help="Optional config YAML: reuse its reporting: block (style/formats/dpi/"
        "figures/tables/qc_figures/html_report) — parity with the "
        "end-of-training hook. Explicit CLI flags override it.",
    )
    report_parser.add_argument(
        "--task",
        default=None,
        # Must equal sorted(TASK_PRESETS). Written out rather than derived
        # because importing `reporting.pipeline` costs ~3.3s and this runs while
        # building the parser for EVERY command, including `--help`; the rest of
        # this module imports reporting lazily inside handlers for the same
        # reason. `calibration` was missing here, so `TASK_PRESETS["calibration"]`
        # existed and was unreachable from the command line -- an advertised
        # preset nothing could select (non-negotiable 8). Agreement is enforced by
        # `test_report_task_choices_cover_every_preset`, which is where drift gets
        # caught instead of at 3.3s per invocation.
        choices=[
            "calibration",
            "default",
            "diffusion",
            "gan",
            "reconstruction",
            "super_resolution",
            "synthesis",
            "vae",
        ],
        help="Task preset that picks the default figure/table set "
        "(default: 'default', or the config's reporting.task).",
    )
    report_parser.add_argument("--method", default=None, help="Method label for plots.")
    report_parser.add_argument(
        "--figures",
        default=None,
        help="Comma-separated figure ids to render, or 'all' for every registered "
        "figure. Default: the --task preset plus the QC figures (with --compare, the "
        "comparison set); data-less figures are skipped with a recorded reason. "
        "e.g. --figures fig_1_2_learning_curves,qc_group_strip",
    )
    report_parser.add_argument(
        "--out-subdir",
        default=None,
        help="Subdirectory under exp-dir to write artifacts (default: 'report').",
    )
    report_parser.add_argument(
        "--seed", type=int, default=None, help="Seed stamped onto figure metadata."
    )
    report_parser.add_argument(
        "--dataset-version",
        default=None,
        help="Dataset version stamped onto figure metadata.",
    )
    report_parser.add_argument(
        "--cohort-json",
        type=Path,
        default=None,
        help="Path to a JSON file with cohort fields (train_n, val_n, test_n, age_mean, ...).",
    )
    report_parser.add_argument(
        "--html",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write (--html) or skip (--no-html) the run's hub page under <run>/report/hub/. "
        "Default: on (or the config's reporting.html_report).",
    )
    report_parser.add_argument(
        "--interactive",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit (--interactive) or skip (--no-interactive) the interactive "
        "plotly layer (2-D/3-D viewers, hoverable plots). Falls back to "
        "static PNGs when plotly is not installed. Overrides the config.",
    )
    report_parser.add_argument(
        "--qc",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include (--qc) or skip (--no-qc) the QC figures. "
        "Default: on (or the config's reporting.qc_figures).",
    )
    report_parser.add_argument(
        "--style",
        default=None,
        # Must equal the ReportStyle enum; written out for the same import-cost
        # reason as --task, and pinned by test_report_command.
        choices=["ieee", "nature", "poster", "slides"],
        help="House style: nature (default), ieee, poster or slides "
        "(or the config's reporting.style).",
    )
    report_parser.add_argument(
        "--catalog",
        action="store_true",
        help="Render every registered figure and table from built-in synthetic examples "
        "into --exp-dir (created if missing), to see what the report can draw.",
    )
    report_parser.add_argument(
        "--compare",
        action="store_true",
        help="Cross-run report: compare every run under --exp-dir (or the --arms list) "
        "and write mosaics, per-case error bars, curves and a results table to "
        "<exp-dir>/comparison/. Each inference/reverse_<key>/ pass of a run (campaign infer "
        "--reverse-mode) is one more arm, <label>@<key>, differing in the test phase only.",
    )
    report_parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Build the campaign hub over --exp-dir (one run, one campaign, or a folder of "
        "campaigns) into --out-root (default: --exp-dir, or <run>/report/hub for one run) from "
        "the outputs already written; draws no new figures.",
    )
    report_parser.add_argument(
        "--sync-mlflow",
        action="store_true",
        help="With --dashboard: first load every run under --exp-dir into a local MLflow store "
        "(needs the `tracking` extra), so the hub links to MLflow's compare and image views. "
        "Unchanged runs are skipped.",
    )
    report_parser.add_argument(
        "--tracking-uri",
        default=None,
        help="With --sync-mlflow: the MLflow store (default sqlite:///<hub>/mlflow.db).",
    )
    report_parser.add_argument(
        "--arms",
        nargs="+",
        type=Path,
        default=None,
        help="With --compare: the run directories to compare, in order "
        "(default: every run discovered under --exp-dir).",
    )
    report_parser.add_argument(
        "--labels",
        default=None,
        help="With --compare: comma-separated arm labels, one per run before its "
        "reverse-keyed passes are added (default: run names with their shared prefix/suffix removed).",
    )
    report_parser.add_argument(
        "--baseline",
        default=None,
        help="With --compare: the arm label the others are tested against.",
    )
    report_parser.add_argument(
        "--view",
        default="selected",
        choices=["selected", "final", "common"],
        help="Which validation pass every table, error bar and image is read at: the "
        "early-stopping pass (selected, default), the last pass (final), or, with "
        "--compare, the last pass every arm reached (common; a single run reads its last).",
    )
    report_parser.add_argument(
        "--metrics",
        default=None,
        help="With --compare or --contrasts: 'all' (every metric any phase logged) or a "
        "comma-separated list of base names (psnr, nmse, cjv, ...). --compare's default "
        "is its headline panels; contrast folders default to all.",
    )
    report_parser.add_argument(
        "--phases",
        default=None,
        help="Comma-separated subset of val,train,test (test = inference results). "
        "Default: all three.",
    )
    report_parser.add_argument(
        "--max-panels",
        type=int,
        default=12,
        help="Metric panels per figure; more metrics continue in <figure>_2, _3, ...",
    )
    report_parser.add_argument(
        "--train-window",
        type=int,
        default=50,
        help="Training rows averaged (the last N at or before the selected pass).",
    )
    report_parser.add_argument(
        "--contrasts",
        type=Path,
        default=None,
        help="A contrast file (YAML): each declared comparison is rendered alone into "
        "<out-root>/<name>/ with its figures, tables, CSV data and paired statistics. "
        "The file owns the checkpoint view.",
    )
    report_parser.add_argument(
        "--contrast-pairs",
        choices=["vs_baseline", "pairs"],
        default=None,
        help="Contrast folders for every arm under --exp-dir, with no file: each arm "
        "against --baseline (Holm-corrected together), or every pair of arms. "
        "--out-root defaults to <exp-dir>/contrasts.",
    )
    report_parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="With --contrasts: the directory that receives one folder per contrast. "
        "With --dashboard: the directory that receives the hub.",
    )
    report_parser.add_argument(
        "--only",
        default=None,
        help="With --contrasts: comma-separated contrast names to (re)write.",
    )
    report_parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="With --contrasts: overrides the file's results_root for relative run paths.",
    )
    report_parser.set_defaults(func=report)
