"""``spectramr bench``: time an engine-ready bundle and write ``bench_report.json``."""

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def bench(args: argparse.Namespace) -> int:
    """Run the bundle and write the report to ``args.out`` (the only writer of that file).

    Host-side, once per run; an unknown runtime or power backend raises in ``run_bench``.
    """
    from spectramr.exports.bench.bundle import BenchBundle
    from spectramr.exports.bench.harness import run_bench
    from spectramr.exports.bench.report import REPORT_FILENAME, write_bench_report

    root = Path(args.bundle)
    n = len(json.loads((root / "sites.json").read_text()))
    report = run_bench(
        BenchBundle(root=root, n_slices=n),
        args.runtime,
        args.device,
        args.power,
        tuple(filter(None, args.papi_events.split(","))),
        args.single_run,
    )
    out = write_bench_report(report, args.out or Path(REPORT_FILENAME))
    logger.info("bench report written to %s", out)
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("bench", help="Benchmark an engine-ready bundle (CPU/ORT)")
    parser.add_argument("--bundle", type=Path, required=True, help="Bundle directory")
    parser.add_argument("--runtime", default="ort", help="Runtime (only 'ort' is wired)")
    parser.add_argument("--power", default="rapl", help="Registered power backend name")
    parser.add_argument("--papi-events", default="", help="Comma-separated PAPI events to count")
    parser.add_argument(
        "--single-run", action="store_true", help="One pass only; refuse events that do not fit"
    )
    parser.add_argument("--device", default=None, help="Device; 'cpu' is the only wired provider")
    parser.add_argument(
        "--out", type=Path, default=None, help="Report path (default bench_report.json)"
    )
    parser.set_defaults(func=bench)
