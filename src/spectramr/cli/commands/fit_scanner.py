"""``spectramr fit-scanner``."""

import argparse
from pathlib import Path

#: Names of ``scan_unknowns.UNKNOWNS``, written out so that ``--help`` does not import torch.
UNKNOWN_NAMES = (
    "b0", "b1", "gradient_delay", "gradient_scale", "drift", "motion", "tr", "te", "ti", "flip",
)  # fmt: skip


def _sequence(text: str) -> tuple[str, Path]:
    name, _, path = text.partition("=")
    if not name or not path:
        raise argparse.ArgumentTypeError(f"{text!r} is not CONTRAST=FILE.seq")
    return name, Path(path)


def fit_scanner(args: argparse.Namespace) -> int:
    """Fit the scanner behind one slice of a session file."""
    import torch

    from spectramr.core.compute_device import resolve_torch_device
    from spectramr.pipelines.fit_proposals import Proposer
    from spectramr.pipelines.fit_scanner import DEFAULT_UNKNOWNS
    from spectramr.pipelines.fit_scanner import fit_scanner as run

    device = resolve_torch_device(args.device, pipeline="fit-scanner", source="--device").device
    proposer = None
    if args.world_model is not None:
        proposer = Proposer(args.world_model, args.draws, args.seed or 0)
    elif args.draws:
        raise SystemExit("--draws needs --world-model")
    if args.seed is not None and not args.draws:
        raise SystemExit("--seed is of --draws")
    report = run(
        args.input, args.output, device=torch.device(device), index=args.slice,
        unknowns=args.fit or DEFAULT_UNKNOWNS, sequences=dict(args.sequence), shots=args.motion_states,
        dwell_us=args.dwell_us, contrasts=args.contrasts, proposer=proposer,
    )  # fmt: skip
    for scan in report["scans"]:
        print(f"{scan['name']}: sequence {scan['sequence']}")
    before, after = report["misfit"]["before"], report["misfit"]["after"]
    print(f"misfit {before:.3g} -> {after:.3g} (1 is noise alone)")
    for name, scans in report["estimates"].items():
        for scan, rows in scans.items():
            for row in rows:
                said = "" if row["told"] else "   not told by these scans"
                print(
                    f"{name:<15}{scan:<12}{row['index']:>3} {row['name']:<9}"
                    f"{row['value']:>10.4g} +- {row['error']:.2g} {row['unit']}{said}"
                )
    print(f"fit.json, scanner.yaml and corrected.h5 in {args.output}")
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "fit-scanner",
        help="Find the scanner behind measured k-space of a known object",
        description="Fits field, gradient errors, settings and movement to one slice of a session "
        "file that holds tissue maps (docs/session_file.rst), each with an error bar, and writes a "
        "preset for data.scanner_twin.scanners and the scans without their faults.",
    )
    parser.add_argument("--input", "-i", required=True, type=Path, help="Session file")
    parser.add_argument("--output", "-o", required=True, type=Path, help="Folder for the results")
    parser.add_argument("--slice", type=int, default=0, help="Slice of the file (default: 0)")
    parser.add_argument(
        "--contrasts", nargs="+", default=None, help="Scans of the file to explain (default: all)"
    )
    parser.add_argument(
        "--fit", nargs="+", choices=UNKNOWN_NAMES, default=None,
        help="What is unknown (default: b0 b1 gradient_delay motion)",
    )  # fmt: skip
    parser.add_argument(
        "--sequence", action="append", type=_sequence, default=[], metavar="CONTRAST=FILE.seq",
        help="Pulseq file a contrast was made with; else rebuilt from its stated settings",
    )  # fmt: skip
    parser.add_argument(
        "--motion-states", type=int, default=4,
        help="Groups of lines between which the patient is taken to lie still (default: 4)",
    )  # fmt: skip
    parser.add_argument(
        "--dwell-us", type=float, default=None,
        help="Readout time a sample of a rebuilt sequence, us (default: 20)",
    )  # fmt: skip
    parser.add_argument(
        "--world-model", type=Path, default=None, metavar="CHECKPOINT",
        help="Scan world model that proposes the tissue maps, instead of those of the file",
    )  # fmt: skip
    parser.add_argument(
        "--draws", type=int, default=0,
        help="Let the world model propose the settings too, this many times, and rank the proposals "
        "by how well they explain the k-space (default: 0, the settings of the file)",
    )  # fmt: skip
    parser.add_argument("--seed", type=int, default=None, help="Seed of --draws (default: 0)")
    parser.add_argument("--device", default=None, help="cuda (default), cuda:N or cpu")
    parser.set_defaults(func=fit_scanner)


__all__ = ["attach_subparsers", "fit_scanner"]
