"""``spectramr campaign evaluate``."""

import argparse
import logging
from pathlib import Path

from spectramr.cli.inference_dispatch import (
    add_legacy_timesteps_flag,
    add_pe_gap_rule_flag,
)
from spectramr.cli.inference_dispatch_reverse import add_reverse_read_flags

logger = logging.getLogger(__name__)


def campaign_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a completed campaign."""
    from spectramr.application.release_gate import release_exit_code, release_rows
    from spectramr.config.schemas.campaign import (
        CampaignConfigSchema,
        EvaluationConfigSchema,
    )
    from spectramr.infrastructure.orchestration.campaign_evaluator import (
        CampaignEvaluator,
        keyed_pass_to_read,
    )
    from spectramr.infrastructure.orchestration.campaign_state import CampaignState

    try:
        state = CampaignState.load(Path(args.campaign_dir) / "campaign_state.json")

        # Load evaluation config from campaign YAML if available
        eval_config = EvaluationConfigSchema()
        campaign_cfg = None
        if state.campaign_config_path:
            campaign_cfg = CampaignConfigSchema.from_yaml(state.campaign_config_path)
            eval_config = campaign_cfg.evaluation

        evaluator = CampaignEvaluator(
            eval_config=eval_config,
            legacy_checkpoint_timesteps=getattr(args, "legacy_checkpoint_timesteps", None),
            pe_gap_rule=getattr(args, "pe_gap_rule", None),
            reverse_mode=getattr(args, "reverse_mode", None),
            reverse_observed_input=getattr(args, "reverse_observed_input", None),
            inference_pass=getattr(args, "inference_pass", None),
        )
        report = evaluator.evaluate(state, campaign=campaign_cfg)
        print(report.summary)
        rows = release_rows(Path(args.campaign_dir))
        report.bench = next(r for r in rows if r.check == "bench")
        for row in rows if getattr(args, "release", False) else [report.bench]:
            print(f"{row.check}: {row.status.value} {row.observed} {row.reason}")

        # Generate plots if configured
        if eval_config.generate_plots:
            from spectramr.infrastructure.reporting.dashboard.campaign import build_campaign_report

            print(f"\nDashboard: {build_campaign_report(args.campaign_dir)['index']}")

        # Export LaTeX if configured or --latex flag
        if args.latex or eval_config.export_latex:  # noqa: SIM102
            if report.leaderboard is not None:
                latex = CampaignEvaluator.leaderboard_to_latex(report.leaderboard)
                key = keyed_pass_to_read(
                    getattr(args, "reverse_mode", None),
                    getattr(args, "reverse_observed_input", None),
                    getattr(args, "inference_pass", None),
                )
                stem = "leaderboard" if key is None else f"leaderboard_{key}"
                latex_path = Path(args.campaign_dir) / f"{stem}.tex"
                latex_path.write_text(latex)
                print(f"LaTeX table: {latex_path}")

        return release_exit_code(rows) if getattr(args, "release", False) else 0
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        import traceback

        traceback.print_exc()
        return 1


def attach_subparsers(campaign_sub: argparse._SubParsersAction) -> None:
    # campaign evaluate
    ce = campaign_sub.add_parser("evaluate", help="Evaluate a completed campaign")
    ce.add_argument("campaign_dir", type=Path, help="Campaign output directory")
    ce.add_argument("--latex", action="store_true", help="Export LaTeX leaderboard table")
    ce.add_argument(
        "--release",
        action="store_true",
        help="Print every release-gate row; exit 2 on a FAIL or UNVERIFIED row (SKIP rows do not block)",
    )
    add_legacy_timesteps_flag(ce, "every evaluated arm's checkpoint")
    add_pe_gap_rule_flag(ce, "every evaluated arm")
    add_reverse_read_flags(ce)
    ce.add_argument(
        "--inference-pass",
        default=None,
        metavar="SUBDIR",
        help=(
            "Read every arm's inference/<SUBDIR>/ pass, e.g. override_<hash> written by `campaign "
            "infer -O`; a name that is no keyed pass, or an arm without it, is refused. "
            "Excludes --reverse-mode."
        ),
    )
    ce.set_defaults(func=campaign_evaluate)
