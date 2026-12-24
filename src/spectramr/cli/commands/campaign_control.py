"""``spectramr campaign status`` and ``campaign cancel``."""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def campaign_status(args: argparse.Namespace) -> int:
    """Check campaign progress."""
    from spectramr.infrastructure.orchestration.campaign_orchestrator import (
        CampaignOrchestrator,
    )

    base_dir = str(args.base_dir) if args.base_dir else "."
    orchestrator = CampaignOrchestrator(base_dir=base_dir, dry_run=args.dry_run)
    try:
        orchestrator.check_progress(str(args.campaign_dir))
        return 0
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        return 1


def campaign_cancel(args: argparse.Namespace) -> int:
    """Cancel all active jobs in a campaign."""
    from spectramr.infrastructure.orchestration.campaign_orchestrator import (
        CampaignOrchestrator,
    )

    base_dir = str(args.base_dir) if args.base_dir else "."
    orchestrator = CampaignOrchestrator(base_dir=base_dir)
    try:
        orchestrator.cancel_campaign(str(args.campaign_dir))
        return 0
    except Exception as e:
        logger.error(f"Cancel failed: {e}")
        return 1


def attach_status(campaign_sub: argparse._SubParsersAction) -> None:
    # campaign status
    cst = campaign_sub.add_parser("status", help="Check campaign progress")
    cst.add_argument("campaign_dir", type=Path, help="Campaign output directory")
    cst.add_argument("--base-dir", type=Path, default=None)
    cst.add_argument("--dry-run", action="store_true")
    cst.set_defaults(func=campaign_status)


def attach_cancel(campaign_sub: argparse._SubParsersAction) -> None:
    # campaign cancel
    cc = campaign_sub.add_parser("cancel", help="Cancel all active jobs")
    cc.add_argument("campaign_dir", type=Path, help="Campaign output directory")
    cc.add_argument("--base-dir", type=Path, default=None)
    cc.set_defaults(func=campaign_cancel)
