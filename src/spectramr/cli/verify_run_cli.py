"""``spectramr verify-run RUN_DIR``: the CLI half; the comparison is ``application.verify_run``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def run_verify(args: argparse.Namespace) -> int:
    from spectramr.application.verify_run import render_table, verify_run

    # The console prints INFO to stdout, which must carry only the JSON under --json.
    previous = logging.root.manager.disable
    if args.json:
        logging.disable(logging.INFO)
    try:
        report = verify_run(args.run_dir, args.trace, strict=args.strict)
    except Exception as exc:  # exit 1 means "disagrees"; a tool failure must not read as one
        print(f"verify-run could not read {args.run_dir}: {type(exc).__name__}: {exc}")
        return 2
    finally:
        logging.disable(previous)
    if args.json:
        print(json.dumps(report.to_json(), indent=2, default=str))
        if report.notice:  # stdout carries only the JSON
            print(report.notice, file=sys.stderr)
    else:
        print(render_table(report))
    return report.exit_code


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "verify-run",
        help="Compare what a run declared with what it built and computed at step 0 "
        "and prove its PLAN.bend (exit 0 agree, 1 disagree, 2 no usable trace, an undecided "
        "prover, or a partial plan under --strict).",
    )
    parser.add_argument("run_dir", type=Path, help="Run directory holding the step-0 trace.")
    parser.add_argument("--json", action="store_true", help="Emit the report as JSON.")
    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Trace to read instead of the latest step0_trace[.resume_<n>].json in RUN_DIR.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 2 when PLAN.bend is partial (some intent unverified, e.g. bend not installed).",
    )
    parser.set_defaults(func=run_verify)
