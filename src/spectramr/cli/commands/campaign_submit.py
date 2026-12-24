"""``spectramr campaign submit``."""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def campaign_submit(args: argparse.Namespace) -> int:
    """Submit all experiments in a campaign."""
    from spectramr.infrastructure.orchestration.campaign_orchestrator import (
        CampaignOrchestrator,
    )

    base_dir = str(args.base_dir) if args.base_dir else "."
    # --only is a comma-separated list. --include / --exclude are repeatable
    # `key=value` selectors (key in {name, role, tag.<key>}).
    only = [s for raw in (args.only or []) for s in raw.split(",") if s]
    # --slurm is `key=value`, repeatable. Split once from the left so a value
    # containing '=' survives; the orchestrator owns key/type validation.
    slurm_overrides: dict[str, str] = {}
    for raw in getattr(args, "slurm", None) or []:
        if "=" not in raw:
            logger.error(f"Invalid --slurm {raw!r}: expected 'key=value' form.")
            return 1
        key, value = raw.split("=", 1)
        slurm_overrides[key.strip()] = value.strip()
    # --time is sugar for --slurm time=...; two spellings of one value must agree.
    if getattr(args, "time", None) is not None:
        if slurm_overrides.get("time", args.time) != args.time:
            logger.error("Conflicting --time and --slurm time=...; pass one.")
            return 1
        slurm_overrides["time"] = args.time
    try:
        orchestrator = CampaignOrchestrator(
            base_dir=base_dir,
            dry_run=args.dry_run,
            resume=args.resume,
            fresh=args.fresh,
            only=only,
            include=args.include or [],
            exclude=args.exclude or [],
            where=getattr(args, "where", "slurm") or "slurm",
            slurm_overrides=slurm_overrides,
            array_concurrency=getattr(args, "concurrency", None),
        )
    except ValueError as e:
        logger.error(f"Campaign submission failed: {e}")
        return 1
    try:
        state = orchestrator.submit_campaign(str(args.config))
        print(state.summary_table())
        return 0
    except Exception as e:
        logger.error(f"Campaign submission failed: {e}")
        return 1


def attach_subparsers(campaign_sub: argparse._SubParsersAction) -> None:
    # campaign submit
    cs = campaign_sub.add_parser("submit", help="Submit a campaign to the cluster")
    cs.add_argument("config", type=Path, help="Path to campaign YAML")
    cs.add_argument("--base-dir", type=Path, default=None, help="Project root directory")
    cs.add_argument("--dry-run", action="store_true", help="Validate without submitting")
    cs_resume = cs.add_mutually_exclusive_group()
    cs_resume.add_argument(
        "--resume",
        action="store_true",
        help="Continue a prior submission: skip arms it completed or still runs, "
        "and resume every submitted arm from its latest checkpoint.",
    )
    cs_resume.add_argument(
        "--fresh",
        action="store_true",
        help="Start every arm at iteration 0; requeued array links still resume "
        "their own run. Array arms with checkpoints already in their output dir "
        "are refused. With neither flag, array arms run --prod, which resumes any "
        "checkpoint present, and per-arm/container arms start fresh.",
    )
    cs.add_argument(
        "--where",
        default="slurm",
        choices=["slurm", "docker", "apptainer"],
        help="Per-arm execution target: slurm (sbatch, default) or docker/"
        "apptainer (run each arm in a container, sequentially; parallel-mode only).",
    )
    cs.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="NAME[,NAME...]",
        help="Run only the named arms (comma-separated; repeatable).",
    )
    cs.add_argument(
        "--include",
        action="append",
        default=None,
        metavar="key=value",
        help=(
            "Include selector (repeatable). key is one of "
            "'name', 'role', or 'tag.<key>'. Multiple --include "
            "selectors combine via OR."
        ),
    )
    cs.add_argument(
        "--exclude",
        action="append",
        default=None,
        metavar="key=value",
        help="Exclude selector (same syntax as --include; repeatable).",
    )
    cs.add_argument(
        "--slurm",
        action="append",
        default=None,
        metavar="key=value",
        help=(
            "SLURM resource override (repeatable), applied on top of the "
            "campaign's slurm_defaults and any per-arm override: e.g. "
            "--slurm gpus=4 --slurm cpus_per_task=32. Keys are the "
            "slurm_defaults fields (partition, time, mem, cpus_per_task, "
            "gpus, nodes, ntasks, mail_type); an unknown key raises. Set "
            "gpus here rather than in the YAML — under a sharded strategy "
            "the world size also sets the effective batch."
        ),
    )
    cs.add_argument(
        "--concurrency",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Array arms: max tasks running at once (the %%N of --array). "
            "Overrides the campaign's array_concurrency."
        ),
    )
    cs.add_argument(
        "--time",
        default=None,
        metavar="HH:MM:SS",
        help="Wall-clock limit per job (per array task), e.g. 48:00:00. Same as --slurm time=...",
    )
    cs.set_defaults(func=campaign_submit)
