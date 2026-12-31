"""``spectramr audit-pair``: check that two arms differ only in their declared factor."""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def audit_pair(args: argparse.Namespace) -> int:
    """Exit 0 when the pair is single-factor, 2 when another key differs."""
    from spectramr.infrastructure.validation.paired_arms_audit import audit_paired_arms

    result = audit_paired_arms(args.arm_a, args.arm_b)
    logger.log(logging.INFO if result.passed else logging.ERROR, "%s", result.render())
    return 0 if result.passed else 2


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("audit-pair", help="Check two arms form a single-factor A/B")
    parser.add_argument("arm_a", type=Path, help="Arm A YAML")
    parser.add_argument("arm_b", type=Path, help="Arm B YAML")
    parser.set_defaults(func=audit_pair)
