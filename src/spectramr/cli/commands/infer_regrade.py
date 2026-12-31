"""The ``infer --test-split`` and ``infer --calibrate-residual`` re-grade passes."""

import argparse
import os
from pathlib import Path

from spectramr.cli.commands.train import train
from spectramr.cli.commands.train_distributed import train_distributed


def _infer_calibrate_residual(args: argparse.Namespace) -> int:
    """Fit ``<checkpoint>.residual_calibration.json``: a validate-only pass on the calibration split.

    The pass is the test-split re-grade under ``validation.sampling.residual.calibrate``, so it
    builds, resumes and routes its output exactly as that does; the split and the leakage check
    are checked here first, before anything loads.
    """
    from spectramr.cli.inference_dispatch import (
        CALIBRATE_RESIDUAL_OVERRIDE,
        calibrate_residual_conflict,
        normalize_inference_overrides,
    )

    if conflict := calibrate_residual_conflict(args):
        raise SystemExit(f"infer: {conflict}.")
    if args.config is None:
        raise SystemExit("infer --calibrate-residual needs --config: it names the arm calibrated.")
    checkpoint = Path(args.checkpoint)
    if checkpoint.parent.name != "checkpoints":
        raise SystemExit(
            f"infer --calibrate-residual: {checkpoint} is not under a run's checkpoints/ "
            "directory, so the run whose frozen settings it was trained under is unknown."
        )
    from spectramr.config.overrides import apply_overrides
    from spectramr.infrastructure.calibration.residual_calibration import (
        calibration_pass_settings,
    )
    from spectramr.infrastructure.validation.resolved_config_rebuild import regrade_settings

    try:
        lines = [*normalize_inference_overrides(getattr(args, "override", None))]
        lines.append(CALIBRATE_RESIDUAL_OVERRIDE)
        calibration_pass_settings(apply_overrides(regrade_settings(checkpoint)[0], lines))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"infer --calibrate-residual: {exc}") from exc
    return _infer_test_split(args, extra_overrides=(CALIBRATE_RESIDUAL_OVERRIDE,))


def _infer_test_split(args: argparse.Namespace, *, extra_overrides: tuple[str, ...] = ()) -> int:
    """Score the held-out test set on ``--checkpoint``; ``--with-validation`` validates first.

    Under torchrun (sharded arms) it takes the distributed entry, as their training did.
    """
    if args.config is None:
        raise SystemExit("infer --test-split needs --config: it names the arm being graded.")
    if getattr(args, "output", None) is not None:
        raise SystemExit(
            "infer --test-split takes no --output: it writes to the inference/ directory of the run."
        )
    checkpoint = Path(args.checkpoint)
    if checkpoint.parent.name != "checkpoints":
        raise SystemExit(
            f"infer --test-split: {checkpoint} is not under a run's checkpoints/ directory, so "
            "the run its test results belong to is unknown."
        )
    from spectramr.cli.inference_dispatch import normalize_inference_overrides, write_source
    from spectramr.cli.manifest_dispatch import _run_dir_overrides, requires_process_group
    from spectramr.core.run_artifacts import inference_dir, validation_pass_override
    from spectramr.infrastructure.validation.resolved_config_rebuild import regrade_declared

    # The checkpoint is graded under the settings its run froze, not the YAML as edited since.
    # The re-grade writes its own resolved_config.json, so it goes to <run>/inference/ (the
    # campaign_infer destination) and never into the run's canonical record.
    try:
        declared, artifact = regrade_declared(checkpoint)
        overrides = normalize_inference_overrides(getattr(args, "override", None))
        overrides += list(extra_overrides)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"infer --test-split: {exc}") from exc
    from spectramr.infrastructure.calibration.ood_gate_runtime import refuse_gated_test_split
    from spectramr.infrastructure.checkpointing.restore import read_calibration_section

    gate_cfg = (declared.get("certification") or {}).get("ood_gate") or {}
    if gate_cfg.get("require_gate"):  # the checkpoint is read only when a gate is required
        refuse_gated_test_split(read_calibration_section(checkpoint))
    # Refused before the build: single-process, the build raises only after loading the data.
    strategy = str((declared.get("parallel") or {}).get("strategy") or "none")
    if "WORLD_SIZE" not in os.environ and requires_process_group(strategy):
        raise SystemExit(
            f"infer --test-split: the run froze parallel.strategy={strategy!r}, which needs a "
            "process group. Launch it under torch.distributed.run:\n"
            "    python -m torch.distributed.run --nproc_per_node=1 -m spectramr.cli infer "
            f"--test-split --config {args.config} --checkpoint {checkpoint}"
        )
    reverse_mode = getattr(args, "reverse_mode", None)
    reverse_obs = getattr(args, "reverse_observed_input", None)
    reverse_lines: list[str] = []
    if reverse_mode is not None or reverse_obs is not None:
        from spectramr.infrastructure.validation.resolved_config_rebuild import regrade_settings
        from spectramr.infrastructure.validation.reverse_override import (
            reverse_override_defects,
            reverse_overrides,
        )

        try:
            frozen_settings, _ = regrade_settings(checkpoint)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"infer --test-split: {exc}") from exc
        defects = reverse_override_defects(frozen_settings, reverse_mode, reverse_obs)
        if defects:
            raise SystemExit(f"infer --test-split: {defects[0]}")
        reverse_lines = reverse_overrides(reverse_mode, reverse_obs)
    if overrides:
        from spectramr.config.overrides import apply_overrides
        from spectramr.infrastructure.validation.resolved_config_rebuild import regrade_settings

        try:
            apply_overrides(regrade_settings(checkpoint)[0], overrides)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"infer --test-split: -O: {exc}") from exc
    out = inference_dir(checkpoint.parent.parent, reverse_mode, reverse_obs, overrides)
    routed = _run_dir_overrides(out, declared)
    legacy_t = getattr(args, "legacy_checkpoint_timesteps", None)
    if legacy_t is not None:
        from spectramr.infrastructure.validation.inference_settings import (
            legacy_override_defects,
            legacy_timesteps_override,
        )

        defects = legacy_override_defects(declared, legacy_t)
        if defects:
            raise SystemExit(f"infer --test-split: {defects[0]}")
        routed += ["--override", legacy_timesteps_override(legacy_t)]
    pe_gap_rule = getattr(args, "pe_gap_rule", None)
    if pe_gap_rule is not None:
        from spectramr.infrastructure.validation.inference_settings import (
            PE_GAP_RULE_FLAG,
            pe_gap_override_defects,
            pe_gap_rule_override,
        )

        model = declared.get("model") or {}
        defects = pe_gap_override_defects(
            model.get("model_type"), model.get("model_kwargs") or {}, pe_gap_rule
        )
        if defects:
            raise SystemExit(f"infer --test-split: {PE_GAP_RULE_FLAG} {pe_gap_rule}: {defects[0]}")
        routed += ["--override", pe_gap_rule_override(pe_gap_rule)]
    validation_line = validation_pass_override(getattr(args, "with_validation", False), overrides)
    for line in [*reverse_lines, *overrides, validation_line]:
        routed += ["--override", line]
    write_source(
        out,
        checkpoint=str(checkpoint),
        config=str(args.config),
        settings=str(artifact),
        reverse_mode=reverse_mode,
        reverse_observed_input=reverse_obs,
        overrides=overrides,
    )
    run_args = argparse.Namespace(
        config=str(args.config),
        resume=str(checkpoint),
        validate_only=True,
        frozen_config=True,
        device=getattr(args, "device", None),
        override=[a for a in routed if a != "--override"],
        backend=None,
    )
    if "WORLD_SIZE" in os.environ:
        return train_distributed(run_args)
    return train(run_args)
