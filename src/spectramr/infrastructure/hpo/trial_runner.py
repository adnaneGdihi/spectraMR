"""One HPO trial: write its YAML, run the trainer in a subprocess, read the objective from its CSV.

The trainer writes ``validation_metrics.csv`` beside ``training_metrics.csv`` under
``training.output_dir`` (``validation_csv_for``). A trial returns the **raw** value of each objective
column, exactly as written; the study carries the direction. A trial with no value for an objective
raises ``HPOObjectiveError``: a sentinel would rank, and a trial that produced nothing must not.
"""

from __future__ import annotations

import copy
import csv
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from spectramr.core.seeding import SEED_STAMP_COLUMNS
from spectramr.infrastructure.hpo.dotted_override import apply_dotted_override
from spectramr.infrastructure.training.validation_rows import validation_csv_for


class HPOObjectiveError(RuntimeError):
    """A trial finished without an objective metric, so it has no value to report."""


@dataclass(frozen=True)
class Objective:
    metric: str  # exact column of validation_metrics.csv
    direction: str  # "minimize" | "maximize"

    def __post_init__(self) -> None:
        if self.direction not in ("minimize", "maximize"):
            raise ValueError(f"direction must be 'minimize' or 'maximize'; got {self.direction!r}.")


def read_latest_metrics(csv_path: Path) -> dict[str, float]:
    """The last row of a metrics CSV, scalar columns only."""
    if not csv_path.exists():
        return {}
    with csv_path.open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    out: dict[str, float] = {}
    for k, v in rows[-1].items():
        if k in SEED_STAMP_COLUMNS:
            continue
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def build_trial_yaml(
    base_config: dict,
    trial_number: int,
    overrides: dict[str, Any],
    output_root: Path,
    max_iterations: int,
    validate_fn: Callable[[dict], None] | None = None,
    run_seed: int | None = None,
) -> Path:
    """Materialize one trial's YAML: the base arm, the sampled overrides, trial-private output paths.

    ``validate_fn`` revalidates the whole sampled config before anything is written, so an invalid
    joint sample raises instead of becoming a crashed (pruned) subprocess.
    """
    cfg = copy.deepcopy(base_config)
    name = f"trial_{trial_number:04d}"
    out = Path(output_root) / name
    out.mkdir(parents=True, exist_ok=True)
    for path, value in overrides.items():
        apply_dotted_override(cfg, path, value)
    if run_seed is not None:
        apply_dotted_override(cfg, "run.seed", int(run_seed))
    cfg.setdefault("training", {})["output_dir"] = str(out)
    cfg["training"]["max_iterations"] = int(max_iterations)
    apply_dotted_override(cfg, "logging.sinks.dir", str(out / "logs"))
    apply_dotted_override(cfg, "logging.identity.experiment", name)
    cfg.pop("artifacts", None)  # no reader (#698); a copied block names the base arm's directory
    cfg.setdefault("metrics", {})["output_dir"] = str(out / "metrics")
    cfg.setdefault("metadata", {})["name"] = name
    if validate_fn is not None:
        validate_fn(cfg)
    yaml_path = out / "config.yaml"
    with open(yaml_path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, indent=2, default_flow_style=False)
    return yaml_path


class SubprocessTrialRunner:
    """Optuna objective: ``runner(trial)`` returns a float (one objective) or a tuple (several)."""

    def __init__(
        self,
        base_config: dict,
        output_root: Path,
        objectives: Sequence[Objective],
        max_iterations: int,
        overrides_fn: Callable[[Any], dict[str, Any]],
        poll_interval_seconds: float = 30.0,
        trial_seed_fn: Callable[[int], int] | None = None,
        validate_fn: Callable[[dict], None] | None = None,
        trial_guard_fn: Callable[[Path], None] | None = None,
    ) -> None:
        if not objectives:
            raise ValueError("at least one objective is required.")
        self.base_config = base_config
        self.output_root = Path(output_root)
        self.objectives = tuple(objectives)
        self.max_iterations = max_iterations
        self.overrides_fn = overrides_fn
        self.trial_seed_fn = trial_seed_fn
        self.poll_interval_seconds = poll_interval_seconds
        self.validate_fn = validate_fn
        self.trial_guard_fn = trial_guard_fn  # raises on a leak; never caught here, so it is not a prune
        self.output_root.mkdir(parents=True, exist_ok=True)

    def __call__(self, trial: Any) -> float | tuple[float, ...]:
        import optuna

        run_seed = None if self.trial_seed_fn is None else self.trial_seed_fn(trial.number)
        if run_seed is not None:
            trial.set_user_attr("run_seed", run_seed)
        yaml_path = build_trial_yaml(
            self.base_config,
            trial.number,
            self.overrides_fn(trial),
            self.output_root,
            self.max_iterations,
            self.validate_fn,
            run_seed,
        )
        val_csv = validation_csv_for(yaml_path.parent / "logs" / "training_metrics.csv")
        cmd = [sys.executable, "-m", "spectramr.cli", "train", "--config", str(yaml_path)]
        single = len(self.objectives) == 1
        last_step = -1
        with open(yaml_path.parent / "train.log", "w") as log:
            proc = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            try:
                while proc.poll() is None:
                    time.sleep(self.poll_interval_seconds)
                    row = read_latest_metrics(val_csv)
                    step = int(row.get("iteration", -1))
                    value = row.get(self.objectives[0].metric)
                    # Optuna forbids intermediate reports in a multi-objective study.
                    if single and value is not None and step != last_step:
                        last_step = step
                        trial.report(value, step)
                        if trial.should_prune():
                            proc.terminate()
                            proc.wait(timeout=30)
                            raise optuna.TrialPruned()
                proc.wait()
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                raise
        if proc.returncode != 0:
            # Pruned, not valued: a crash point must not feed the sampler.
            raise optuna.TrialPruned()
        if self.trial_guard_fn is not None:
            self.trial_guard_fn(yaml_path.parent)
        row = read_latest_metrics(val_csv)
        missing = [o.metric for o in self.objectives if o.metric not in row]
        if missing:
            raise HPOObjectiveError(
                f"trial {trial.number} finished without {missing} in {val_csv}; a trial with no "
                "value must not be ranked. Check the column names against the file's header."
            )
        out = tuple(row[o.metric] for o in self.objectives)
        return out[0] if single else out
