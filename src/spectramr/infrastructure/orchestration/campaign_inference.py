"""``campaign infer``: grade every finished arm's best checkpoint on its held-out test split.

One SLURM array, one task per arm; each task is the arm's own ``train --validate-only`` on the
checkpoint ``checkpointing.select`` resolves (best, else latest), writing into
``<arm>/inference/``. Nothing here touches the arm's training-time ``test/`` or ``final_eval.json``.
An arm that cannot be graded (no checkpoint, no frozen ``resolved_config.json`` to rebuild its
settings from, config not found, ``inference/`` already there without ``force``) is listed with its reason and fails the command rather than shrinking the array silently.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.core.dispatch_snapshot import write_snapshot
from spectramr.core.run_artifacts import inference_dir, pass_subdir, validation_pass_override
from spectramr.infrastructure.orchestration.campaign_inference_checks import (
    _checkpoint,
    _frozen_config_missing,
    _legacy_defect,
    _override_defect,
    _pe_gap_defect,
    _resolve_config,
    _reverse_defect,
    _scored_manifest,
    _unfinished,
)
from spectramr.infrastructure.orchestration.campaign_state import CampaignState
from spectramr.infrastructure.orchestration.slurm_backend import SLURMBackend

logger = logging.getLogger(__name__)

MANIFEST = "inference_manifest.txt"
CHECKPOINTS = "inference_checkpoints.txt"
STATE = "inference_state.json"
OVERRIDES = "inference_overrides.txt"


@dataclass
class ArmPlan:
    name: str
    config: str | None
    run_dir: str
    checkpoint: str | None = None
    rule: str | None = None
    skip_reason: str | None = None
    #: The test manifest the training run's own pass scored (``test_metrics.json``), shown so the
    #: split being re-graded is visible; the task resolves its own from the run's frozen config.
    test_manifest: str | None = None
    #: A skip that is not a failure: the arm already has its result (rerun with ``force`` to redo).
    already_done: bool = False


def dispatch_dir_name(
    reverse_mode: str | None = None,
    reverse_observed_input: str | None = None,
    overrides: list[str] | tuple[str, ...] = (),
) -> str:
    """``dispatch_inference``, keyed so two passes' concurrent arrays keep their audit/yield files apart."""
    sub = pass_subdir(reverse_mode, reverse_observed_input, overrides)
    return "dispatch_inference" if sub is None else f"dispatch_inference_{sub}"


def state_file(
    reverse_mode: str | None = None,
    reverse_observed_input: str | None = None,
    overrides: list[str] | tuple[str, ...] = (),
) -> str:
    """``inference_state.json``, keyed like the output directory so passes keep their own record."""
    sub = pass_subdir(reverse_mode, reverse_observed_input, overrides)
    return STATE if sub is None else STATE.replace(".json", f"_{sub}.json")


def plan_inference(
    campaign_dir: str | Path,
    base_dir: str | Path,
    *,
    only: list[str] | None = None,
    force: bool = False,
    legacy_checkpoint_timesteps: int | None = None,
    pe_gap_rule: str | None = None,
    reverse_mode: str | None = None,
    reverse_observed_input: str | None = None,
    overrides: list[str] | None = None,
) -> list[ArmPlan]:
    """One plan per arm of ``campaign_state.json``; arms are located under ``campaign_dir``.

    ``legacy_checkpoint_timesteps`` is checked against each arm's frozen ``model_kwargs`` here, so
    an arm on another ladder is listed with its reason instead of failing inside the array;
    ``pe_gap_rule`` likewise, against an arm that builds no ``pe_gap`` plane, and the reverse-loop
    override against the arm's frozen reverse keys, and the ``-O`` list (normalised by the CLI)
    against the arm's frozen settings. Under either override an arm is done only when its own
    :func:`~spectramr.core.run_artifacts.pass_subdir` child of ``inference/`` holds a result.

    The recorded ``output_dir`` is a cluster path, so only its last component is trusted: the arm's
    directory is ``<campaign_dir>/<that name>``, which also works on a downloaded tree.
    """
    campaign_dir, base = Path(campaign_dir), Path(base_dir)
    if reverse_observed_input is not None and reverse_mode is None:
        raise ValueError("--reverse-observed-input needs --reverse-mode: the output dir is keyed by it")
    overrides = list(overrides or [])
    out_sub = pass_subdir(reverse_mode, reverse_observed_input, overrides)
    state = CampaignState.load(campaign_dir / "campaign_state.json")
    wanted = set(only or [])
    unknown = (
        wanted
        - {e.name for e in state.experiments}
        - {Path(e.output_dir or "").name for e in state.experiments}
    )
    if unknown:
        raise ValueError(f"--only names no arm of this campaign: {sorted(unknown)}")
    plans: list[ArmPlan] = []
    for exp in state.experiments:
        stem = Path(exp.output_dir or exp.name).name
        if wanted and not ({exp.name, stem} & wanted):
            continue
        run_dir = campaign_dir / stem
        plan = ArmPlan(exp.name, _resolve_config(exp.config_path, base), str(run_dir))
        plan.test_manifest = _scored_manifest(run_dir)
        plans.append(plan)
        if plan.config is None:
            plan.skip_reason = f"config not found: {exp.config_path}"
        elif (why := _unfinished(exp.status, run_dir)) is not None:
            plan.skip_reason = why
        elif plan.test_manifest is None:
            # Without a declared test set the task would run only the validation pass and write
            # no final_eval.json while reporting success.
            plan.skip_reason = f"{run_dir.name}/test_metrics.json is missing: the training run scored no test split"
        elif stem != Path(plan.config).stem:
            # The array writes <campaign>/<config stem>/inference, so the two names must agree.
            plan.skip_reason = (
                f"recorded output dir {stem!r} is not the config stem {Path(plan.config).stem!r}"
            )
        elif (
            out := inference_dir(run_dir, reverse_mode, reverse_observed_input, overrides)
        ).joinpath("final_eval.json").exists() and not force:
            plan.skip_reason = (
                f"{out.relative_to(run_dir)}/ already holds a result; pass --force to redo it"
            )
            plan.already_done = True
        else:
            ckpt, rule = _checkpoint(run_dir)
            if ckpt is None:
                plan.skip_reason = f"no checkpoint under {run_dir}/checkpoints"
            elif (frozen := _frozen_config_missing(ckpt)) is not None:
                plan.skip_reason = frozen
            elif (legacy := _legacy_defect(ckpt, legacy_checkpoint_timesteps)) is not None:
                plan.skip_reason = legacy
            elif (pe_gap := _pe_gap_defect(ckpt, pe_gap_rule)) is not None:
                plan.skip_reason = pe_gap
            elif (
                reverse := _reverse_defect(ckpt, reverse_mode, reverse_observed_input)
            ) is not None:
                plan.skip_reason = f"{out_sub}: {reverse}"
            elif (bad := _override_defect(ckpt, overrides)) is not None:
                plan.skip_reason = f"{out_sub}: {bad}"
            else:
                plan.checkpoint, plan.rule = str(ckpt), rule
    return plans


def submit_inference(
    plans: list[ArmPlan],
    campaign_dir: str | Path,
    base_dir: str | Path,
    *,
    dry_run: bool = False,
    concurrency: int | None = None,
    slurm_overrides: dict[str, Any] | None = None,
    legacy_checkpoint_timesteps: int | None = None,
    pe_gap_rule: str | None = None,
    reverse_mode: str | None = None,
    reverse_observed_input: str | None = None,
    overrides: list[str] | None = None,
    with_validation: bool = False,
) -> int | None:
    """Freeze the manifest + checkpoint list and submit ONE array; returns the job id (``None`` on dry run).

    ``legacy_checkpoint_timesteps`` and ``pe_gap_rule`` reach every task as frozen ``--override``
    lines (the plans already checked them per arm) and are stamped in ``inference_state.json``.
    The reverse-loop override travels the same way; each task reads it back from those lines to
    key its output directory, and the record goes to :func:`state_file` of that key. The ``-O``
    list is appended to the same lines and keys the directory, dispatch dir and record likewise.
    Every task scores its test set alone unless ``with_validation``.
    """
    overrides = list(overrides or [])
    campaign_dir, base = Path(campaign_dir), Path(base_dir).resolve()
    runnable = [p for p in plans if p.skip_reason is None]
    if not runnable:
        raise ValueError("no arm can be graded; nothing to submit")
    state = CampaignState.load(campaign_dir / "campaign_state.json")
    campaign_cfg = _campaign_config(state.campaign_config_path, base)
    params = campaign_cfg.slurm_defaults.model_dump()
    params.update(slurm_overrides or {})

    manifest_text = "\n".join(str(p.config) for p in runnable) + "\n"
    checkpoints_text = "\n".join(str(p.checkpoint) for p in runnable) + "\n"
    manifest, checkpoints = campaign_dir / MANIFEST, campaign_dir / CHECKPOINTS
    overrides_path, overrides_text = None, None
    override_kwargs: dict[str, str] = {}
    from spectramr.infrastructure.validation.inference_settings import (
        legacy_timesteps_override,
        pe_gap_rule_override,
    )
    from spectramr.infrastructure.validation.reverse_override import (
        reverse_overrides,
        reverse_source,
    )

    lines: list[str] = []
    if legacy_checkpoint_timesteps is not None:
        lines.append(legacy_timesteps_override(legacy_checkpoint_timesteps))
    if pe_gap_rule is not None:
        lines.append(pe_gap_rule_override(pe_gap_rule))
    lines += reverse_overrides(reverse_mode, reverse_observed_input)
    lines += overrides
    lines.append(validation_pass_override(with_validation, overrides))
    if lines:
        overrides_path = campaign_dir / OVERRIDES
        overrides_text = "\n".join(lines) + "\n"
        override_kwargs = {"overrides_file": str(overrides_path), "overrides_file_text": overrides_text}
    snapshot_text = None
    if not dry_run:  # a dry run writes nothing
        manifest.write_text(manifest_text)
        checkpoints.write_text(checkpoints_text)
        if overrides_path is not None:
            overrides_path.write_text(overrides_text)
        snapshot_text = write_snapshot(manifest, str(base)).read_text()

    script = SLURMBackend.generate_array_job_script(
        manifest_path=str(manifest),
        n_tasks=len(runnable),
        output_base=str(campaign_dir),
        base_dir=str(base),
        concurrency=concurrency or campaign_cfg.array_concurrency,
        dispatch_dir=str(
            campaign_dir / dispatch_dir_name(reverse_mode, reverse_observed_input, overrides)
        ),
        slurm_params=params,
        manifest_text=manifest_text,
        snapshot_text=snapshot_text,
        inference_checkpoints=str(checkpoints),
        inference_checkpoints_text=checkpoints_text,
        **override_kwargs,
    )
    job_id = SLURMBackend(dry_run=dry_run).submit_job(script)
    record = {
        "job_id": None if dry_run else job_id,
        "legacy_checkpoint_timesteps": legacy_checkpoint_timesteps,
        "pe_gap_rule": pe_gap_rule,
        "with_validation": with_validation,
        **reverse_source(reverse_mode, reverse_observed_input),
        **({"overrides": overrides} if overrides else {}),
        "arms": {p.name: {**asdict(p), "task": i} for i, p in enumerate(runnable)},
    }
    if not dry_run:
        (campaign_dir / state_file(reverse_mode, reverse_observed_input, overrides)).write_text(
            json.dumps(record, indent=2)
        )
    return None if dry_run else job_id


def campaign_slurm_params(
    campaign_dir: str | Path, base_dir: str | Path, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The SLURM parameters an inference array would request: the campaign's defaults, overridden."""
    state = CampaignState.load(Path(campaign_dir) / "campaign_state.json")
    params = _campaign_config(state.campaign_config_path, Path(base_dir).resolve()).slurm_defaults
    return {**params.model_dump(), **(overrides or {})}


def _campaign_config(recorded: str, base: Path) -> CampaignConfigSchema:
    path = Path(recorded)
    if not path.is_file():
        path = base / recorded
    if not path.is_file():
        raise FileNotFoundError(
            f"campaign config {recorded!r} not found (also tried under {base}); the array takes "
            "its SLURM defaults from it, so it is not guessed."
        )
    return CampaignConfigSchema.from_yaml(str(path))


__all__ = ["ArmPlan", "dispatch_dir_name", "plan_inference", "state_file", "submit_inference"]
