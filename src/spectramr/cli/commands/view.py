"""``spectramr view``."""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def view(args: argparse.Namespace) -> int:
    """Open volumes in an installed viewer."""
    from spectramr.infrastructure.reporting.viewer import open_volumes

    try:
        return open_volumes(
            args.image,
            overlays=args.overlay,
            segmentation=args.segmentation,
            viewer=args.viewer,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("view", help="Open result volumes in ITK-SNAP or FSLeyes")
    parser.add_argument("image", type=Path)
    parser.add_argument("--overlay", type=Path, action="append", default=[])
    parser.add_argument("--segmentation", type=Path, default=None)
    parser.add_argument("--viewer", choices=["itksnap", "fsleyes"], default=None)
    parser.set_defaults(func=view)
