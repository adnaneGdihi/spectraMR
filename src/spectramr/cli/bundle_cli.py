"""``spectramr bundle pack|verify|infer``: the CLI half of ``application.model_bundle``."""

from __future__ import annotations

import argparse
from pathlib import Path

from spectramr.cli.model_card_cli import checkpoint_from_args


def run_pack(args: argparse.Namespace) -> int:
    import yaml

    from spectramr.application.model_bundle import pack_bundle

    card = yaml.safe_load(args.card.read_text())
    print(pack_bundle(checkpoint_from_args(args), card, args.out))
    return 0


def run_verify(args: argparse.Namespace) -> int:
    from spectramr.application.model_bundle import verify_bundle

    print(verify_bundle(args.bundle).model_dump_json(indent=2))
    return 0


def run_infer(args: argparse.Namespace) -> int:
    from spectramr.application.model_bundle import WEIGHTS_NAME, verify_bundle
    from spectramr.cli.app import main

    verify_bundle(args.bundle)
    if args.output.resolve().is_relative_to(args.bundle.resolve()):
        raise ValueError("--output may not lie inside the bundle: it would break its checksums")
    argv = [
        "infer",
        "--checkpoint",
        str(args.bundle / WEIGHTS_NAME),
        "--input",
        str(args.input.resolve()),
        "--output",
        str(args.output.resolve()),
    ]
    if args.device is not None:
        argv += ["--device", args.device]
    return main(argv)


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "bundle", help="Pack, verify or run a local model bundle (nothing is uploaded)."
    )
    verbs = parser.add_subparsers(dest="bundle_verb", required=True)
    pack = verbs.add_parser("pack", help="Pack a checkpoint and a card into a versioned folder.")
    pack.add_argument("checkpoint", type=Path, help="A checkpoint file, or a run directory.")
    pack.add_argument("--select", default="best", help="Run-directory selector (default: best).")
    pack.add_argument(
        "--card", type=Path, required=True, help="YAML with the required card fields."
    )
    pack.add_argument("--out", type=Path, required=True, help="Directory to create the bundle in.")
    pack.set_defaults(func=run_pack)
    verify = verbs.add_parser("verify", help="Check a bundle's files, checksums and config.")
    verify.add_argument("bundle", type=Path)
    verify.set_defaults(func=run_verify)
    infer = verbs.add_parser("infer", help="Verify a bundle, then run `spectramr infer` from it.")
    infer.add_argument("bundle", type=Path)
    infer.add_argument("--input", "-i", type=Path, required=True)
    infer.add_argument("--output", "-o", type=Path, required=True)
    infer.add_argument("--device", default=None, help="As in `spectramr infer`.")
    infer.set_defaults(func=run_infer)
