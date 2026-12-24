"""``spectramr campaign`` and its sub-subcommands."""

import argparse

from spectramr.cli.commands import campaign_control as campaign_control_cmd
from spectramr.cli.commands import campaign_evaluate as campaign_evaluate_cmd
from spectramr.cli.commands import campaign_submit as campaign_submit_cmd
from spectramr.cli.commands import campaign_watch as campaign_watch_cmd


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # Campaign command (with sub-subcommands)
    campaign_parser = subparsers.add_parser(
        "campaign", help="Manage experiment campaigns (submit/status/evaluate/cancel/infer/profile)"
    )
    campaign_sub = campaign_parser.add_subparsers(dest="campaign_action", required=True)

    campaign_submit_cmd.attach_subparsers(campaign_sub)

    campaign_control_cmd.attach_status(campaign_sub)

    campaign_evaluate_cmd.attach_subparsers(campaign_sub)

    campaign_control_cmd.attach_cancel(campaign_sub)

    campaign_watch_cmd.attach_subparsers(campaign_sub)

    from spectramr.cli.campaign_infer import attach as _attach_campaign_infer

    _attach_campaign_infer(campaign_sub)

    from spectramr.cli.campaign_profile import attach as _attach_campaign_profile

    _attach_campaign_profile(campaign_sub)
