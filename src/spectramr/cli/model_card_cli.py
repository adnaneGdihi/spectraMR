"""``spectramr model-card CHECKPOINT``: the CLI half; the card is ``application.release_model_card``."""

from __future__ import annotations

import argparse
from pathlib import Path


def run_model_card(args: argparse.Namespace) -> int:
    from spectramr.application.release_model_card import model_card_from_manifest
    from spectramr.infrastructure.checkpointing import codecs
    from spectramr.infrastructure.checkpointing.manifest import require_manifest
    from spectramr.infrastructure.checkpointing.ref import resolve

    ref = (
        {"run_dir": str(args.checkpoint), "select": args.select}
        if args.checkpoint.is_dir()
        else args.checkpoint
    )
    state = codecs.read(resolve(ref))
    manifest = require_manifest(state["meta"], context="infer")
    if "legacy" in manifest:
        print(f"model-card: {manifest['reason']}; convert the checkpoint first")
        return 2
    card = model_card_from_manifest(manifest, state.get("ops"))
    print(card.generate_markdown_report())
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        card.save_json(args.out / "model_card.json")
    return 0


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "model-card",
        help="Print the model card a checkpoint's manifest supports (exit 2 for a "
        "checkpoint without a manifest; a 'defaulted' field refuses).",
    )
    parser.add_argument("checkpoint", type=Path, help="A checkpoint file, or a run directory.")
    parser.add_argument("--select", default="best", help="Run-directory selector (default: best).")
    parser.add_argument(
        "--out", type=Path, default=None, help="Directory to write model_card.json into."
    )
    parser.set_defaults(func=run_model_card)
