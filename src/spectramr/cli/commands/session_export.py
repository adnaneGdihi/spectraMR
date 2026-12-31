"""``spectramr session-export``."""

import argparse
from pathlib import Path


def session_export(args: argparse.Namespace) -> int:
    """Write validation sessions of an arm as session files."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.pipelines.session_export import export_sessions

    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    paths = export_sessions(TrainingSettings.from_yaml(str(args.config)), args.output, args.limit)
    print(f"{len(paths)} session file(s) in {args.output}")
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "session-export",
        help="Write an arm's validation sessions as the files `infer` reads",
        description="For arms with data.scanner_twin.item: session. An existing file is not "
        "overwritten.",
    )
    parser.add_argument("--config", "-c", required=True, type=Path, help="YAML of the arm")
    parser.add_argument("--output", "-o", required=True, type=Path, help="Folder for the files")
    parser.add_argument("--limit", type=int, default=None, help="Number of sessions (default: all)")
    parser.set_defaults(func=session_export)
