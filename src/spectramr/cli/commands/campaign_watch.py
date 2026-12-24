"""``spectramr campaign watch``."""

import argparse
import logging
from pathlib import Path

from spectramr.cli.inference_dispatch import add_legacy_timesteps_flag, add_pe_gap_rule_flag

logger = logging.getLogger(__name__)


def campaign_watch(args: argparse.Namespace) -> int:
    """Watch campaign progress and auto-evaluate when complete.

    Polls SLURM at a configurable interval (default 300s / 5 min).
    When all experiments reach terminal state, automatically runs
    the full evaluation pipeline (statistics + plots + LaTeX).
    """
    import time as _time

    from spectramr.config.schemas.campaign import (
        CampaignConfigSchema,
        EvaluationConfigSchema,
    )
    from spectramr.infrastructure.orchestration.campaign_evaluator import (
        CampaignEvaluator,
    )
    from spectramr.infrastructure.orchestration.campaign_orchestrator import (
        CampaignOrchestrator,
    )

    base_dir = str(args.base_dir) if args.base_dir else "."
    poll_interval = args.poll_interval
    orchestrator = CampaignOrchestrator(base_dir=base_dir)

    logger.info(f"👁️  Watching campaign: {args.campaign_dir}")
    logger.info(f"   Poll interval: {poll_interval}s")
    logger.info("   Press Ctrl+C to stop watching\n")

    try:
        while True:
            state = orchestrator.check_progress(str(args.campaign_dir))

            if state.all_terminal:
                n_completed = len(state.completed)
                n_failed = len(state.failed)
                logger.info(
                    f"\n🏁 All experiments terminal: {n_completed} completed, {n_failed} failed"
                )

                if n_completed < 2:
                    logger.warning(
                        "Fewer than 2 experiments completed — "
                        "skipping evaluation (need ≥2 for comparison)"
                    )
                    return 0

                # Auto-evaluate
                logger.info("\n📊 Starting automated evaluation...\n")
                eval_config = EvaluationConfigSchema()
                campaign_cfg = None
                if state.campaign_config_path:
                    campaign_cfg = CampaignConfigSchema.from_yaml(state.campaign_config_path)
                    eval_config = campaign_cfg.evaluation

                evaluator = CampaignEvaluator(
                    eval_config=eval_config,
                    legacy_checkpoint_timesteps=getattr(args, "legacy_checkpoint_timesteps", None),
                    pe_gap_rule=getattr(args, "pe_gap_rule", None),
                )
                report = evaluator.evaluate(state, campaign=campaign_cfg)
                print(report.summary)

                if eval_config.generate_plots:
                    from spectramr.infrastructure.reporting.dashboard.campaign import (
                        build_campaign_report,
                    )

                    print(f"\nDashboard: {build_campaign_report(args.campaign_dir)['index']}")

                if eval_config.export_latex and report.leaderboard is not None:
                    latex = CampaignEvaluator.leaderboard_to_latex(report.leaderboard)
                    latex_path = Path(args.campaign_dir) / "leaderboard.tex"
                    latex_path.write_text(latex)
                    print(f"LaTeX table: {latex_path}")

                return 0

            # Not all terminal — sleep and poll again
            progress = state.progress_fraction
            logger.info(f"  ⏳ Progress: {progress:.0%} — next poll in {poll_interval}s\n")
            _time.sleep(poll_interval)

    except KeyboardInterrupt:
        logger.info("\n👋 Watch cancelled by user")
        return 0
    except Exception as e:
        logger.error(f"Watch failed: {e}")
        return 1


def attach_subparsers(campaign_sub: argparse._SubParsersAction) -> None:
    # campaign watch
    cw = campaign_sub.add_parser("watch", help="Watch progress and auto-evaluate when complete")
    cw.add_argument("campaign_dir", type=Path, help="Campaign output directory")
    cw.add_argument("--base-dir", type=Path, default=None)
    cw.add_argument(
        "--poll-interval",
        type=int,
        default=300,
        help="Seconds between SLURM polls (default: 300 = 5 min)",
    )
    add_legacy_timesteps_flag(cw, "every evaluated arm's checkpoint")
    add_pe_gap_rule_flag(cw, "every evaluated arm")
    cw.set_defaults(func=campaign_watch)
