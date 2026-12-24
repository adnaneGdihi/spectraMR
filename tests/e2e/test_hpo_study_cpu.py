"""A real two-objective study on CPU: real trainer subprocesses, real Optuna, no stub.

Two trials of a 10-iteration dummy-model arm on synthetic data. The values the study ranks must be the
last row of each trial's own ``validation_metrics.csv`` (never a sentinel), the trials must differ, and
the study must hold a Pareto front. This also pins the real column names (``val_loss``, ``val_mae``).
"""

from __future__ import annotations

import csv
import functools
import json
from pathlib import Path

import optuna
import pytest
import yaml

from spectramr.config.schemas.hpo_study import HPOStudySchema
from spectramr.pipelines import hpo as hpo_mod

pytestmark = [pytest.mark.e2e, pytest.mark.slow]

REPO = Path(__file__).parents[2]
LR = "optimization.optimizer.learning_rate"


def _arm(tmp_path: Path) -> Path:
    arm = yaml.safe_load(
        (REPO / "experiments/inprogress/dummy/dummy_reconstruction.yaml").read_text()
    )
    arm["training"]["device"] = "cpu"
    arm["training"]["output_dir"] = str(tmp_path / "arm_out")
    arm["training"]["max_iterations"] = 10
    arm["logging"]["sinks"]["dir"] = str(tmp_path / "arm_out" / "logs")
    arm.setdefault("run", {})["device"] = "cpu"
    data = arm["data"]
    data["dataset_type"] = "synthetic"
    data["source"] = {"root": str(tmp_path)}
    data["sampling"] = {
        "patch_size": [16, 16, 1],
        "num_synthetic_samples": 16,
        "samples_per_volume": 4,
        "queue_length": 8,
    }
    data["acquisition"] = {
        "phase_encode_axis": -1,
        "acquired_pe_lines": {"FLAIR": 198, "T1": 195, "T2": 195},
    }
    for k in ("volume_format", "slice_aware", "synthetic_samples", "staging"):
        data.pop(k, None)
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(arm))
    return path


def _tail(path: Path, n: int = 150) -> str:
    if not path.exists():
        return f"<{path} was not written>\n"
    text = path.read_text(errors="replace")
    lines = [ln for ln in text.splitlines() if "fake_tensor.py" not in ln]
    return "\n".join(lines[-n:]) + "\n"


def test_two_trials_two_objectives_run_through_the_real_trainer(tmp_path, monkeypatch):
    monkeypatch.setenv("FORCE_CPU", "true")
    monkeypatch.setenv("SPECTRAMR_DEBUG", "1")  # the trainer logs its full traceback on a crash
    monkeypatch.setenv("SPECTRAMR_CACHE_ROOT", str(tmp_path / "cache"))  # no writes under HOME
    monkeypatch.setattr(
        hpo_mod,
        "SubprocessTrialRunner",
        functools.partial(hpo_mod.SubprocessTrialRunner, poll_interval_seconds=1.0),
    )
    study_path = tmp_path / "s.hpo.yaml"
    study_path.write_text(
        yaml.safe_dump(
            {
                "base": str(_arm(tmp_path)),
                "objective": [
                    {"metric": "val_loss", "direction": "minimize"},
                    {"metric": "val_mae", "direction": "minimize"},
                ],
                "parameters": {LR: {"dist": "loguniform", "low": 1.0e-5, "high": 1.0e-2}},
                "num_trials": 2,
                "max_iterations_per_trial": 10,
                "output_dir": str(tmp_path / "hpo"),
            }
        )
    )
    study = HPOStudySchema.from_yaml(str(study_path))
    result = hpo_mod.run_hpo(study, study_path)

    trials = result.study.trials
    # A crashed trainer is recorded PRUNED; the trial's own log is the only place its cause lives.
    tails = "".join(
        f"\n--- trial {t.number} ({t.state.name}) train.log tail ---\n"
        + _tail(tmp_path / "hpo" / "trials" / f"trial_{t.number:04d}" / "train.log")
        for t in trials
        if t.state != optuna.trial.TrialState.COMPLETE
    )
    assert [t.state for t in trials] == [optuna.trial.TrialState.COMPLETE] * 2, tails
    assert trials[0].params[LR] != trials[1].params[LR]
    for t in trials:
        csv_path = (
            tmp_path
            / "hpo"
            / "trials"
            / f"trial_{t.number:04d}"
            / "logs"
            / "validation_metrics.csv"
        )
        last = list(csv.DictReader(csv_path.open()))[-1]
        assert t.values == pytest.approx([float(last["val_loss"]), float(last["val_mae"])])
    assert result.study.best_trials
    front = json.loads((tmp_path / "hpo" / "best_trial.json").read_text())["trials"]
    assert front and all(len(t["values"]) == 2 for t in front)
