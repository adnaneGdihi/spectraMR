"""``spectramr campaign infer``: grade a finished campaign's arms on their held-out test split."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from spectramr.cli.inference_dispatch import (
    add_calibrate_residual_flag,
    add_inference_override_flag,
    add_legacy_timesteps_flag,
    add_pe_gap_rule_flag,
    add_with_validation_flag,
)
from spectramr.cli.inference_dispatch_reverse import add_reverse_override_flags

logger = logging.getLogger(__name__)


def attach(campaign_sub) -> None:
    """Register ``campaign infer`` on the ``campaign`` sub-parsers."""
    ci = campaign_sub.add_parser(
        "infer",
        help="Re-run each arm's held-out test pass from its best checkpoint into <arm>/inference",
    )
    ci.add_argument("campaign_dir", type=Path, help="Campaign output directory")
    ci.add_argument("--base-dir", type=Path, default=None, help="Project root (default: .)")
    ci.add_argument("--only", action="append", default=[], help="Arm name or dir stem; repeatable")
    ci.add_argument("--force", action="store_true", help="Redo an arm that already has inference/")
    ci.add_argument("--concurrency", type=int, default=None, help="Array %%N throttle")
    ci.add_argument("--slurm", action="append", default=[], metavar="KEY=VALUE")
    ci.add_argument("--time", default=None, help="Sugar for --slurm time=...")
    ci.add_argument("--dry-run", action="store_true", help="Plan and print; submit nothing")
    ci.add_argument(
        "--check",
        action="store_true",
        help="Compare each arm's inference/ with its training-time test pass; submit nothing",
    )
    ci.add_argument("--rtol", type=float, default=1e-3, help="--check relative tolerance")
    ci.add_argument("--atol", type=float, default=1e-6, help="--check absolute tolerance")
    add_legacy_timesteps_flag(ci, "every selected arm's checkpoint")
    add_pe_gap_rule_flag(ci, "every selected arm")
    add_reverse_override_flags(ci, "every selected arm")
    add_inference_override_flag(ci, "every selected arm")
    add_calibrate_residual_flag(ci, "every selected arm's checkpoint")
    add_with_validation_flag(ci)
    ci.set_defaults(func=campaign_infer)


def campaign_infer(args: argparse.Namespace) -> int:
    from spectramr.cli.inference_dispatch import normalize_inference_overrides
    from spectramr.infrastructure.orchestration.campaign_inference import (
        plan_inference,
        submit_inference,
    )

    only = [s for raw in args.only for s in raw.split(",") if s]
    base_dir = args.base_dir or Path(".")
    legacy_t = getattr(args, "legacy_checkpoint_timesteps", None)
    pe_gap_rule = getattr(args, "pe_gap_rule", None)
    reverse = {
        "reverse_mode": getattr(args, "reverse_mode", None),
        "reverse_observed_input": getattr(args, "reverse_observed_input", None),
    }
    try:
        overrides = normalize_inference_overrides(getattr(args, "override", None))
        if getattr(args, "calibrate_residual", False):
            overrides = _calibration_overrides(args, overrides)
        if args.check:
            if overrides:
                raise ValueError("--check reads finished results; -O changes nothing there")
            if legacy_t is not None:
                raise ValueError("--check reads finished results; --legacy-checkpoint-timesteps loads nothing there")
            if pe_gap_rule is not None:
                raise ValueError("--check reads finished results; --pe-gap-rule builds nothing there")
            if getattr(args, "with_validation", False):
                raise ValueError("--check reads finished results; --with-validation runs nothing there")
            if any(v is not None for v in reverse.values()):
                raise ValueError(
                    "--check compares inference/ with the training-time test pass; "
                    "--reverse-mode / --reverse-observed-input sample nothing there"
                )
            return _check(args, only)
        plans = plan_inference(
            args.campaign_dir,
            base_dir,
            only=only,
            force=args.force,
            legacy_checkpoint_timesteps=legacy_t,
            pe_gap_rule=pe_gap_rule,
            overrides=overrides,
            **reverse,
        )
        if getattr(args, "calibrate_residual", False):
            if not args.force:
                _skip_calibrated(plans)
            _refuse_uncalibratable(plans, overrides, args.campaign_dir, base_dir, _slurm(args))
        for p in plans:
            print(
                f"{p.name}: "
                + (
                    f"SKIP {p.skip_reason}"
                    if p.skip_reason
                    else f"{p.rule} {p.checkpoint} | test split {p.test_manifest}"
                )
            )
        slurm_overrides = _slurm(args)
        failed = [p for p in plans if p.skip_reason and not p.already_done]
        # A request that cannot cover every arm is refused whole; --only is how a subset is asked for.
        if failed and not only:
            print(
                f"refusing to submit a partial array: {len(failed)} arm(s) cannot be graded (above)"
            )
            return 1
        if not any(p.skip_reason is None for p in plans):
            print("nothing to grade (every arm is already done or cannot be graded)")
            return 1 if failed else 0
        job = submit_inference(
            plans,
            args.campaign_dir,
            base_dir,
            dry_run=args.dry_run,
            concurrency=args.concurrency,
            slurm_overrides=slurm_overrides,
            legacy_checkpoint_timesteps=legacy_t,
            pe_gap_rule=pe_gap_rule,
            overrides=overrides,
            with_validation=getattr(args, "with_validation", False),
            **reverse,
        )
    except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
        logger.error("campaign infer failed: %s", exc)
        return 1
    print("dry run: nothing submitted" if args.dry_run else f"submitted array job {job}")
    return 1 if failed else 0


def _calibration_overrides(args: argparse.Namespace, overrides: list[str]) -> list[str]:
    """``--calibrate-residual``: the same array, each task a validate-only calibration pass.

    The pass needs a GPU (non-negotiable 9b), so it is submitted like any re-grade and never run
    here; the plan applies the override to each arm's frozen settings, which refuses an arm
    without a calibration split before anything is submitted.
    """
    from spectramr.cli.inference_dispatch import (
        CALIBRATE_RESIDUAL_OVERRIDE,
        calibrate_residual_conflict,
    )

    if conflict := calibrate_residual_conflict(args):
        raise ValueError(conflict)
    return [*overrides, CALIBRATE_RESIDUAL_OVERRIDE]


def _skip_calibrated(plans: list[Any]) -> None:
    """An arm whose checkpoint carries a READABLE artifact is done; ``--force`` refits it.

    A truncated or otherwise unparsable artifact is not a result: it is refitted, and said so.
    """
    from spectramr.infrastructure.calibration.residual_calibration import (
        calibration_path,
        read_residual_calibration,
    )

    for p in plans:
        if not p.checkpoint or not calibration_path(p.checkpoint).exists():
            continue
        path = calibration_path(p.checkpoint)
        try:
            read_residual_calibration(path)
        except (OSError, ValueError) as exc:
            print(f"{p.name}: {path.name} is unreadable, refitting it ({exc})")
            continue
        p.skip_reason = f"{path.name} exists; pass --force to refit"
        p.already_done = True


def _refuse_uncalibratable(
    plans: list[Any], overrides: list[str], campaign_dir: Path, base_dir: Path, slurm: dict[str, str]
) -> None:
    """Refuse, before submission, every arm whose GPU task would fail or race.

    The pass is single-process. A process-group arm is launched under torchrun with one rank
    per allocated GPU, so an allocation of more than one GPU, node or task is refused for every
    arm. The leakage scan and the contrast check run here too, on the login node, instead of
    inside an allocated GPU task.
    """
    from spectramr.config.overrides import apply_overrides
    from spectramr.infrastructure.calibration.residual_calibration import (
        calibration_pass_settings,
    )
    from spectramr.infrastructure.orchestration.campaign_inference import campaign_slurm_params
    from spectramr.infrastructure.validation.resolved_config_rebuild import regrade_settings

    params = campaign_slurm_params(campaign_dir, base_dir, slurm)
    wide = {k: params.get(k) for k in ("gpus", "nodes", "ntasks") if int(params.get(k) or 1) > 1}
    for p in plans:
        if p.skip_reason is not None or not p.checkpoint:
            continue
        if wide:
            p.skip_reason = (
                f"the calibration pass is single-GPU, single-process; the array requests {wide}"
            )
            continue
        try:
            calibration_pass_settings(apply_overrides(regrade_settings(p.checkpoint)[0], overrides))
        except (OSError, ValueError) as exc:
            p.skip_reason = f"calibration refused: {exc}"


def _slurm(args: argparse.Namespace) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in args.slurm:
        if "=" not in raw:
            raise ValueError(f"invalid --slurm {raw!r}: expected key=value")
        key, value = raw.split("=", 1)
        out[key.strip()] = value.strip()
    if args.time is not None:
        if out.get("time", args.time) != args.time:
            raise ValueError("conflicting --time and --slurm time=...")
        out["time"] = args.time
    return out


def _check(args: argparse.Namespace, only: list[str]) -> int:
    from spectramr.core.run_artifacts import INFERENCE_SUBDIR, is_keyed_pass_name, write_parity
    from spectramr.infrastructure.orchestration.campaign_inference import plan_inference
    from spectramr.infrastructure.orchestration.inference_parity import check_arm

    bad = 0
    for plan in plan_inference(
        args.campaign_dir, args.base_dir or Path("."), only=only, force=True
    ):
        res = check_arm(plan.run_dir, rtol=args.rtol, atol=args.atol)
        inference = Path(plan.run_dir) / INFERENCE_SUBDIR
        # A keyed pass alone creates inference/ too; it is not the default pass checked here.
        if inference.is_dir() and any(not is_keyed_pass_name(p.name) for p in inference.iterdir()):
            write_parity(plan.run_dir, ok=res.ok, reason=res.reason, rtol=args.rtol, atol=args.atol)
        worst = max((m[2] for m in res.metrics.values()), default=float("nan"))
        print(
            f"{plan.name}: {'OK' if res.ok else 'MISMATCH'}  worst rel diff {worst:.3g}"
            + ("" if res.ok else f"  ({res.reason})")
        )
        bad += not res.ok
    return 1 if bad else 0
