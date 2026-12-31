"""``spectramr analyse``: run the steps an analysis YAML declares."""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _describe(name: str) -> str:
    """One step as text: what it does, its ports, outputs and options."""
    from spectramr.infrastructure.analysis import get_analysis

    entry = get_analysis(name)
    lines = [f"{name}: {entry.about}"]
    for port in entry.ports.values():
        notes = [n for n, on in (("optional", port.optional), ("several", port.many)) if on]
        lines.append(f"  reads   {port.name}: {' or '.join(port.kinds)} {' '.join(notes)}".rstrip())
    if callable(entry.writes):
        lines.append("  writes  as its options say")
    else:
        lines += [f"  writes  {out}: {kind}" for out, kind in entry.writes.items()]
    for option, field in entry.options.model_fields.items():
        default = (
            "required" if field.is_required() else field.get_default(call_default_factory=True)
        )
        lines.append(f"  option  {option}: {default}")
    return "\n".join(lines)


def analyse(args: argparse.Namespace) -> int:
    """List the steps, check a config, or run it."""
    if args.list:
        from spectramr.infrastructure.analysis import ANALYSIS_STEPS

        print("\n\n".join(_describe(name) for name in sorted(ANALYSIS_STEPS)))
        return 0
    if args.config is None:
        logger.error("analyse needs --config, or --list")
        return 2
    from spectramr.infrastructure.analysis.plan import AnalysisConfigError
    from spectramr.infrastructure.analysis.runner import check_analysis, run_analysis

    try:
        if args.check:
            plan = check_analysis(args.config)
            print(f"ok: {' -> '.join(step.key for step in plan.steps)}")
            return 0
        written = run_analysis(
            args.config, device=args.device, output=args.output, overwrite=args.overwrite
        )
    except AnalysisConfigError as exc:
        logger.error("[analyse] %s", exc)
        return 2
    logger.info("[analyse] wrote %s", written)
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "analyse",
        help="Analyse images, tables or sequences by the steps a YAML declares; research use only.",
        description=(
            "Run an ordered list of analysis steps (functional and diffusion MRI, elastography, "
            "clean-up, registration, measures, sequence estimates) and write their outputs with a "
            "provenance.json. Research calculations, not a clinical tool."
        ),
    )
    parser.add_argument(
        "--config", type=Path, default=None, help="Analysis YAML (docs/analyse.rst)."
    )
    parser.add_argument(
        "--device", default=None, help="Overrides analysis.device: cuda, cuda:N or cpu."
    )
    parser.add_argument("--output", type=Path, default=None, help="Overrides analysis.output.")
    parser.add_argument(
        "--overwrite", action="store_true", help="Write into an output folder that has files."
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Check the steps, options, files and headers, and run nothing.",
    )  # fmt: skip
    parser.add_argument(
        "--list", action="store_true", help="Print every step with its ports and options."
    )
    parser.set_defaults(func=analyse)
