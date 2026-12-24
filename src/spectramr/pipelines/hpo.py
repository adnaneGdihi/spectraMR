"""The ``spectramr hpo`` verb: run, or check, one study file.

``resolve_study`` (application/hpo) turns the file and its base arm into a validated space and the
effective controls; this module writes the manifest before trial 1, runs the Optuna study through
the subprocess trial runner and records the results.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spectramr.application.hpo.export import INPROGRESS, export_best_arm, pick_trial
from spectramr.application.hpo.fidelity import refuse_pruner_without_pilot, write_fidelity_pilot
from spectramr.application.hpo.site_guard import (
    check_trial_split_sites,
    declared_test_sites,
    refuse_test_site_exposure,
)
from spectramr.application.hpo.study import (
    ResolvedStudy,
    check_resume,
    refuse_prefix_trials,
    resolve_study,
)
from spectramr.application.hpo.validation import HPOSearchSpaceError, validate_sampled_config
from spectramr.config.schemas.hpo_study import HPOStudySchema
from spectramr.infrastructure.hpo.optuna_backend import (
    create_study,
    existing_trials,
    load_study,
    suggest_params,
)
from spectramr.infrastructure.hpo.trial_runner import Objective, SubprocessTrialRunner

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HPOResult:
    resolved: ResolvedStudy
    study: Any
    output_dir: Path
    n_trials_run: int


def check_hpo(
    study: HPOStudySchema, study_path: str | Path, seed: int | None = None
) -> ResolvedStudy:
    """Load, resolve and validate the study; no trial runs."""
    resolved = resolve_study(study, study_path, seed)
    refuse_pruner_without_pilot(resolved, study.fidelity)
    refuse_test_site_exposure(resolved)
    return resolved


def write_pilot_hpo(
    study: HPOStudySchema, study_path: str | Path, dest: str | Path, seed: int | None = None
) -> Path:
    """Write the fidelity pilot of a finished ``pruner: none`` study to ``dest``."""
    return write_fidelity_pilot(resolve_study(study, study_path, seed), Path(dest))


def _refuse_prefix_study(resolved: ResolvedStudy) -> None:
    try:
        stored = load_study(resolved.name, resolved.storage)
    except KeyError:
        return
    refuse_prefix_trials(
        resolved.name,
        n_trials=len(stored.trials),
        stored_directions=[d.name.lower() for d in stored.directions],
        has_manifest=(resolved.output_dir / "study_manifest.json").exists(),
        declared=[o.direction for o in resolved.study.objective],
    )


def _write_manifest(resolved: ResolvedStudy) -> dict[str, Any]:
    _refuse_prefix_study(resolved)
    out = resolved.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest = resolved.manifest()
    path = out / "study_manifest.json"
    if path.exists():
        check_resume(manifest, json.loads(path.read_text()))
    else:
        path.write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def _write_results(study: Any, resolved: ResolvedStudy) -> None:
    out = resolved.output_dir
    names = [o.metric for o in resolved.study.objective]
    with (out / "trials.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["number", "state", "run_seed", *names, *resolved.space])
        for t in study.trials:
            values = list(t.values) if t.values is not None else [""] * len(names)
            w.writerow(
                [
                    t.number,
                    t.state.name,
                    t.user_attrs.get("run_seed", ""),
                    *values,
                    *[t.params.get(p, "") for p in resolved.space],
                ]
            )
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not done:
        return
    front = study.best_trials if len(names) > 1 else [study.best_trial]
    (out / "best_trial.json").write_text(
        json.dumps(
            {
                "objective": [o.model_dump() for o in resolved.study.objective],
                "trials": [
                    {"number": t.number, "values": t.values, "params": t.params} for t in front
                ],
            },
            indent=2,
            default=str,
        )
    )


def _lineage(resolved: ResolvedStudy, trial: Any) -> list[str]:
    manifest = resolved.manifest()
    return [
        f"Exported from study {resolved.study_path} (trial {trial.number}).",
        f"Objective values: {dict(zip([o.metric for o in resolved.study.objective], trial.values, strict=True))}",
        f"Base arm: {resolved.base_path}",
        f"Study identity sha256: {manifest['identity_sha256']}",
    ]


def _select(optuna_study: Any, resolved: ResolvedStudy, trial_number: int | None) -> Any:
    complete = [t for t in optuna_study.trials if t.state.name == "COMPLETE"]
    front = optuna_study.best_trials if len(resolved.study.objective) > 1 and complete else []
    return pick_trial(
        complete, front, resolved.study.objective, resolved.study.select, trial_number
    )


def _write_best_arm(optuna_study: Any, resolved: ResolvedStudy) -> Path | None:
    """``best_arm.yaml`` in the output directory, unless no single best trial exists."""
    try:
        trial = _select(optuna_study, resolved, None)
    except HPOSearchSpaceError as exc:
        logger.warning("no best_arm.yaml written: %s", exc)
        return None
    dest = resolved.output_dir / "best_arm.yaml"
    dest.unlink(missing_ok=True)
    return export_best_arm(resolved.base_dict, trial.params, dest, _lineage(resolved, trial))


def export_hpo(
    study: HPOStudySchema,
    study_path: str | Path,
    dest: str | Path,
    trial_number: int | None,
    seed: int | None = None,
) -> Path:
    """Write the chosen trial of an existing study as a new arm under ``experiments/inprogress/``."""
    resolved = resolve_study(study, study_path, seed)
    name = resolved.name
    try:
        optuna_study = load_study(name, resolved.storage)
    except KeyError as exc:
        raise ValueError(
            f"no study {name!r} in {resolved.storage}; run `spectramr hpo` first, or point "
            "`output_dir`/`storage` at the finished study."
        ) from exc
    trial = _select(optuna_study, resolved, trial_number)
    return export_best_arm(
        resolved.base_dict, trial.params, Path(dest), _lineage(resolved, trial), under=INPROGRESS
    )


def _trial_guard(resolved: ResolvedStudy) -> Callable[[Path], None] | None:
    sites = declared_test_sites(resolved.base_dict)
    if not sites:
        return None
    return lambda trial_dir: check_trial_split_sites(trial_dir, sites)


def run_hpo(study: HPOStudySchema, study_path: str | Path, seed: int | None = None) -> HPOResult:
    """Run (or resume) the study; returns once its trial budget or timeout is spent."""
    resolved = check_hpo(study, study_path, seed)
    manifest = _write_manifest(resolved)
    name = resolved.name
    n_existing = existing_trials(name, resolved.storage)
    # A re-seeded sampler would replay its first random points; key it by the trials already run.
    plan = resolved.plan
    seed = plan.stream("hpo_study", n_existing) % 2**32  # Optuna samplers take 32-bit seeds
    optuna_study = create_study(
        name=name,
        directions=[o.direction for o in study.objective],
        sampler=study.sampler.name,
        seed=seed,
        pruner=study.pruner,
        storage=resolved.storage,
        fidelity=study.fidelity,
    )
    with (resolved.output_dir / "sessions.jsonl").open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "effective_controls": manifest["effective_controls"],
                    "study_seed": resolved.study_seed[0],
                    "sampler_seed_used": seed,
                    "trials_before": n_existing,
                }
            )
            + "\n"
        )
    runner = SubprocessTrialRunner(
        base_config=resolved.base_dict,
        output_root=resolved.output_dir / "trials",
        objectives=[Objective(o.metric, o.direction) for o in study.objective],
        max_iterations=resolved.max_iterations,
        overrides_fn=lambda trial: suggest_params(trial, resolved.space),
        trial_seed_fn=lambda number: plan.stream("hpo_trial", number) % 2**32,
        validate_fn=validate_sampled_config,
        trial_guard_fn=_trial_guard(resolved),
    )
    remaining = max(0, study.num_trials - n_existing)
    if remaining == 0:
        logger.info(
            "study %s already holds %d trials (num_trials=%d)", name, n_existing, study.num_trials
        )
    timeout = None if study.timeout_hours is None else float(study.timeout_hours) * 3600.0
    try:
        # An invalid joint sample fails its trial (recorded FAIL) and the study goes on.
        optuna_study.optimize(
            runner, n_trials=remaining, timeout=timeout, catch=(HPOSearchSpaceError,)
        )
    finally:
        _write_results(optuna_study, resolved)
    _write_best_arm(optuna_study, resolved)
    return HPOResult(resolved, optuna_study, resolved.output_dir, remaining)
