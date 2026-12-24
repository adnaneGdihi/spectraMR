"""Trial runner: the trial YAML, the objective CSV, the no-sentinel rule, and a two-objective study."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import ClassVar

import optuna
import pytest
import yaml

from spectramr.infrastructure.hpo import trial_runner as tr
from spectramr.infrastructure.hpo.trial_runner import (
    HPOObjectiveError,
    Objective,
    SubprocessTrialRunner,
    build_trial_yaml,
    read_latest_metrics,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


@pytest.fixture
def base() -> dict:
    return {
        "metadata": {"name": "base"},
        "training": {"output_dir": "/tmp/x", "max_iterations": 100},
        "logging": {"sinks": {"dir": "/tmp/x/logs"}, "identity": {"experiment": "base"}},
        "artifacts": {"persistent_root": "/tmp/x"},
        "metrics": {"output_dir": "/tmp/x/metrics"},
        "optimization": {"optimizer": {"learning_rate": 1e-3}},
    }


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def test_overrides_are_applied_through_the_dotted_path(base, tmp_path):
    path = build_trial_yaml(base, 7, {"optimization.optimizer.learning_rate": 5e-4}, tmp_path, 2000)
    cfg = _load(path)
    assert cfg["optimization"]["optimizer"]["learning_rate"] == 5e-4
    assert cfg["training"]["max_iterations"] == 2000


def test_a_dotted_override_runs_not_merely_imports(tmp_path):
    """Regression: a function-local import once broke every override unseen; call it."""
    path = build_trial_yaml(
        {"optimization": {"optimizer": {"learning_rate": 1e-3}}},
        7,
        {"optimization.optimizer.learning_rate": 0.5},
        tmp_path,
        1,
    )
    assert _load(path)["optimization"]["optimizer"]["learning_rate"] == 0.5


def test_output_paths_are_trial_private_and_artifacts_is_dropped(base, tmp_path):
    cfg = _load(build_trial_yaml(base, 3, {}, tmp_path, 100))
    out = str(tmp_path / "trial_0003")
    assert cfg["training"]["output_dir"] == out
    assert out in cfg["logging"]["sinks"]["dir"]
    assert cfg["metadata"]["name"] == "trial_0003"
    assert "artifacts" not in cfg


def test_read_latest_metrics(tmp_path):
    assert read_latest_metrics(tmp_path / "nope.csv") == {}
    f = tmp_path / "m.csv"
    f.write_text("step,loss,comment\n1,0.5,a\n2,0.3,warmup\n")
    assert read_latest_metrics(f) == {"step": 2.0, "loss": 0.3}


class _FakeProc:
    """Stands in for the trainer: writes the validation CSV the real one writes, then exits."""

    returncode = 0
    csv_name = "validation_metrics.csv"
    columns: ClassVar[list[str]] = []
    rows: ClassVar[list] = []

    def __init__(self, cmd, **_kw):
        cfg = _load(Path(cmd[-1]))
        logs = Path(cfg["training"]["output_dir"]) / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        # Rows may be callables of the sampled learning rate, so two trials differ.
        lr = cfg["optimization"]["optimizer"]["learning_rate"]
        with (logs / self.csv_name).open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["iteration", "epoch", *self.columns])
            for i, row in enumerate(self.rows):
                vals = row(lr) if callable(row) else row
                w.writerow([10 * (i + 1), i, *vals])

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0


def _runner(tmp_path, monkeypatch, objectives, columns, rows, csv_name="validation_metrics.csv"):
    _FakeProc.columns, _FakeProc.rows, _FakeProc.csv_name = columns, rows, csv_name
    monkeypatch.setattr(tr.subprocess, "Popen", _FakeProc)
    return SubprocessTrialRunner(
        {"training": {}, "logging": {}, "optimization": {"optimizer": {"learning_rate": 1e-3}}},
        tmp_path / "out",
        objectives,
        100,
        lambda t: {
            "optimization.optimizer.learning_rate": t.suggest_float("lr", 1e-5, 1e-2, log=True)
        },
        poll_interval_seconds=0.0,
    )


def test_the_raw_last_row_is_returned_for_a_loss_and_for_psnr(tmp_path, monkeypatch):
    loss = _runner(
        tmp_path, monkeypatch, [Objective("val_loss", "minimize")], ["val_loss"], [[0.9], [0.3]]
    )
    assert loss(optuna.trial.FixedTrial({"lr": 1e-3})) == pytest.approx(0.3)
    psnr = _runner(
        tmp_path, monkeypatch, [Objective("val_psnr", "maximize")], ["val_psnr"], [[20.0], [31.5]]
    )
    assert psnr(optuna.trial.FixedTrial({"lr": 1e-3})) == pytest.approx(31.5)


@pytest.mark.parametrize(
    "columns, csv_name",
    [(["val_psnr_4x"], "validation_metrics.csv"), (["val_psnr"], "loss_log.csv")],
)
def test_a_trial_without_the_metric_has_no_value(tmp_path, monkeypatch, columns, csv_name):
    """PLANTED: a sentinel would rank; a near-miss column and the file nothing writes both raise."""
    r = _runner(
        tmp_path, monkeypatch, [Objective("val_psnr", "maximize")], columns, [[1.0]], csv_name
    )
    with pytest.raises(HPOObjectiveError, match="val_psnr"):
        r(optuna.trial.FixedTrial({"lr": 1e-3}))


def test_a_trial_missing_one_of_two_objectives_has_no_value(tmp_path, monkeypatch):
    objs = [Objective("val_psnr", "maximize"), Objective("val_ssim", "maximize")]
    r = _runner(tmp_path, monkeypatch, objs, ["val_psnr"], [[30.0]])
    with pytest.raises(HPOObjectiveError, match="val_ssim"):
        r(optuna.trial.FixedTrial({"lr": 1e-3}))


def test_a_two_objective_study_returns_one_value_per_objective(tmp_path, monkeypatch):
    """CPU end to end through a real Optuna study: both trials COMPLETE, values are the CSV's last row."""
    from spectramr.infrastructure.hpo.optuna_backend import create_study

    objs = [Objective("val_psnr", "maximize"), Objective("val_loss", "minimize")]
    r = _runner(
        tmp_path,
        monkeypatch,
        objs,
        ["val_psnr", "val_loss"],
        [lambda lr: [10.0, 1.0], lambda lr: [20.0 + 1000 * lr, 0.5 * lr * 100]],
    )
    study = create_study("two", [o.direction for o in objs], "random", seed=0, pruner="none")
    study.optimize(r, n_trials=2)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert len(done) == 2 and done[0].params != done[1].params
    for t in done:
        lr = t.params["lr"]
        assert t.values == pytest.approx([20.0 + 1000 * lr, 0.5 * lr * 100])
    assert study.directions == [
        optuna.study.StudyDirection.MAXIMIZE,
        optuna.study.StudyDirection.MINIMIZE,
    ]
    assert study.best_trials  # a Pareto front exists


def test_a_trial_run_seed_is_written_to_run_seed_and_only_then(base, tmp_path):
    base["run"] = {"seed": 1}
    untouched = _load(build_trial_yaml(base, 0, {}, tmp_path, 10))
    assert untouched["run"]["seed"] == 1
    seeded = _load(build_trial_yaml(base, 0, {}, tmp_path, 10, run_seed=12345))
    assert seeded["run"]["seed"] == 12345


def test_read_latest_metrics_skips_the_seed_stamp_columns(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("iteration,val_psnr,seed,split_seed,seed_rule_version,determinism\n2,30.5,7,42,1.b2,warn\n")
    assert read_latest_metrics(f) == {"iteration": 2.0, "val_psnr": 30.5}


def test_a_trial_guard_failure_is_raised_not_pruned(tmp_path, monkeypatch):
    r = _runner(tmp_path, monkeypatch, [Objective("val_psnr", "maximize")], ["val_psnr"], [[1.0]])

    def guard(trial_dir):
        raise RuntimeError("leak")

    r.trial_guard_fn = guard
    with pytest.raises(RuntimeError, match="leak"):
        r(optuna.trial.FixedTrial({"lr": 1e-3}))
