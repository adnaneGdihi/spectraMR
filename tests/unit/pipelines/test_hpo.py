"""The hpo verb: manifest before trial 1, direction, resume, results (the trainer is stubbed)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import optuna
import pytest
import yaml

from spectramr.application.hpo.validation import HPOSearchSpaceError
from spectramr.config.schemas.hpo_study import HPOStudySchema
from spectramr.core.seeding import SeedPlan
from spectramr.pipelines import hpo as hpo_mod
from spectramr.pipelines.hpo import check_hpo, run_hpo

optuna.logging.set_verbosity(optuna.logging.WARNING)
TEMPLATE = Path(__file__).parents[3] / "experiments/templates/comprehensive_config_template.yaml"
LR = "optimization.optimizer.learning_rate"


class _StubRunner:
    """A known function of the sampled lr in place of a trainer: value = lr * 1e4 (and its negation)."""

    def __init__(self, **kw):
        self.kw = kw
        self.n = len(kw["objectives"])

    def __call__(self, trial):
        lr = self.kw["overrides_fn"](trial)[LR]
        trial.set_user_attr("run_seed", self.kw["trial_seed_fn"](trial.number))
        return lr * 1e4 if self.n == 1 else (lr * 1e4, -lr * 1e4)


def _study(tmp_path: Path, direction="maximize", num_trials=12, high=1.0e-3, base=TEMPLATE, **kw):
    raw = {
        "base": str(base),
        "objective": {"metric": "toy_value", "direction": direction},
        "parameters": {LR: {"dist": "loguniform", "low": 1.0e-5, "high": high}},
        "max_iterations_per_trial": 10,
        "num_trials": num_trials,
        "output_dir": str(tmp_path / "out"),
        **kw,
    }
    path = tmp_path / "s.hpo.yaml"
    path.write_text(yaml.safe_dump(raw))
    return HPOStudySchema.from_yaml(str(path)), path


@pytest.fixture(autouse=True)
def stub_runner(monkeypatch):
    monkeypatch.setattr(hpo_mod, "SubprocessTrialRunner", _StubRunner)


def test_maximise_selects_the_highest_value_and_minimise_the_lowest(tmp_path):
    for direction, pick in (("maximize", max), ("minimize", min)):
        sub = tmp_path / direction
        sub.mkdir()
        study, path = _study(sub, direction)
        res = run_hpo(study, path)
        values = [t.value for t in res.study.trials]
        assert res.study.best_trial.value == pick(values)


def test_the_manifest_is_written_before_results_and_results_are_recorded(tmp_path):
    study, path = _study(tmp_path, num_trials=4)
    res = run_hpo(study, path)
    out = res.output_dir
    manifest = json.loads((out / "study_manifest.json").read_text())
    assert (
        manifest["effective_controls"]["num_trials"] == 4
        and "pruner" in manifest["controls_defaulted"]
    )
    rows = list(csv.DictReader((out / "trials.csv").open()))
    assert len(rows) == 4 and {r["state"] for r in rows} == {"COMPLETE"}
    assert json.loads((out / "best_trial.json").read_text())["trials"][0]["params"][LR] > 0
    assert (out / "sessions.jsonl").read_text().count("\n") == 1


def test_resume_extends_to_the_new_total_and_reseeds(tmp_path):
    study, path = _study(tmp_path, num_trials=3)
    run_hpo(study, path)
    res = run_hpo(study.with_overrides(num_trials=5), path)
    assert len(res.study.trials) == 5 and res.n_trials_run == 2
    sessions = [
        json.loads(line) for line in (res.output_dir / "sessions.jsonl").read_text().splitlines()
    ]
    plan = SeedPlan(master=0)
    assert [s["sampler_seed_used"] for s in sessions] == [
        plan.stream("hpo_study", n) % 2**32 for n in (0, 3)
    ]
    assert {s["study_seed"] for s in sessions} == {0}
    assert len({t.params[LR] for t in res.study.trials}) == 5  # no replayed points


def test_trial_seeds_derive_from_the_study_seed_and_are_stamped(tmp_path):
    study, path = _study(tmp_path, num_trials=3)
    res = run_hpo(study, path, seed=11)
    plan = SeedPlan(master=11)
    rows = list(csv.DictReader((res.output_dir / "trials.csv").open()))
    assert [int(r["run_seed"]) for r in rows] == [plan.stream("hpo_trial", n) % 2**32 for n in range(3)]
    manifest = json.loads((res.output_dir / "study_manifest.json").read_text())
    assert manifest["seeds"]["study"] == 11 and manifest["seeds"]["source"] == "run.seeds.hpo_study"


def test_resume_refuses_a_changed_space(tmp_path):
    study, path = _study(tmp_path, num_trials=2)
    run_hpo(study, path)
    changed, path2 = _study(tmp_path, num_trials=2, high=2.0e-3)
    with pytest.raises(HPOSearchSpaceError, match="changed: space"):
        run_hpo(changed, path2)


def test_a_study_with_pre_fix_trials_refuses_to_resume_naming_the_study(tmp_path):
    study, path = _study(tmp_path, num_trials=2)
    res = run_hpo(study, path)
    # A pre-fix study: trials stored, no identity manifest.
    (res.output_dir / "study_manifest.json").unlink()
    with pytest.raises(HPOSearchSpaceError, match=r"study 's'.*before the direction fix"):
        run_hpo(study, path)


def test_a_study_stored_under_the_other_direction_refuses_to_resume(tmp_path):
    study, path = _study(tmp_path, direction="maximize", num_trials=2)
    run_hpo(study, path)
    flipped = json.loads(json.dumps(yaml.safe_load(path.read_text())))
    flipped["objective"]["direction"] = "minimize"
    path.write_text(yaml.safe_dump(flipped))
    with pytest.raises(HPOSearchSpaceError):  # the identity (or the stored directions) differ
        run_hpo(HPOStudySchema.from_yaml(str(path)), path)


def test_two_objectives_make_a_two_direction_study_and_a_front(tmp_path):
    study, path = _study(
        tmp_path,
        objective=[
            {"metric": "toy_a", "direction": "maximize"},
            {"metric": "toy_b", "direction": "minimize"},
        ],
        num_trials=6,
    )
    res = run_hpo(study, path)
    assert list(res.study.directions) == [
        optuna.study.StudyDirection.MAXIMIZE,
        optuna.study.StudyDirection.MINIMIZE,
    ]
    front = json.loads((res.output_dir / "best_trial.json").read_text())["trials"]
    assert len(front) >= 1 and all(len(t["values"]) == 2 for t in front)


def test_check_runs_no_trial_and_resolves_the_space(tmp_path):
    study, path = _study(tmp_path)
    assert list(check_hpo(study, path).space) == [LR]
    assert not (tmp_path / "out").exists()


def _two(tmp_path, **kw):
    return _study(
        tmp_path,
        objective=[
            {"metric": "toy_a", "direction": "maximize"},
            {"metric": "toy_b", "direction": "minimize"},
        ],
        num_trials=6,
        **kw,
    )


def test_a_single_objective_run_writes_best_arm_with_the_best_trials_value(tmp_path):
    study, path = _study(tmp_path, num_trials=5)
    res = run_hpo(study, path)
    arm = yaml.safe_load((res.output_dir / "best_arm.yaml").read_text())
    assert arm["optimization"]["optimizer"]["learning_rate"] == res.study.best_trial.params[LR]
    assert (res.output_dir / "best_arm.yaml").read_text().startswith("# Exported from study")


def test_several_objectives_without_select_write_the_front_and_no_arm(tmp_path):
    study, path = _two(tmp_path)
    res = run_hpo(study, path)
    assert (res.output_dir / "best_trial.json").exists()
    assert not (res.output_dir / "best_arm.yaml").exists()


def test_select_picks_the_best_on_that_metric_within_the_front(tmp_path):
    study, path = _two(tmp_path, select={"metric": "toy_a"})
    res = run_hpo(study, path)
    arm = yaml.safe_load((res.output_dir / "best_arm.yaml").read_text())
    front = res.study.best_trials
    best = max(front, key=lambda t: t.values[0])
    assert arm["optimization"]["optimizer"]["learning_rate"] == best.params[LR]


def test_export_best_honours_trial_and_the_inprogress_rule(tmp_path, monkeypatch):
    from spectramr.pipelines.hpo import export_hpo

    study, path = _two(tmp_path)
    res = run_hpo(study, path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "experiments/inprogress").mkdir(parents=True)
    with pytest.raises(HPOSearchSpaceError, match="no single best trial"):
        export_hpo(study, path, "experiments/inprogress/a_tuned.yaml", None)
    n = res.study.best_trials[0].number
    out = export_hpo(study, path, "experiments/inprogress/a_tuned.yaml", n)
    lr = yaml.safe_load(out.read_text())["optimization"]["optimizer"]["learning_rate"]
    assert lr == res.study.trials[n].params[LR]
    with pytest.raises(HPOSearchSpaceError, match="rule 11"):
        export_hpo(study, path, tmp_path / "elsewhere.yaml", n)


def test_the_arms_run_seed_changes_neither_the_proposals_nor_the_trial_seeds(tmp_path):
    outcomes = []
    for run_seed in (1, 2):
        arm = yaml.safe_load(TEMPLATE.read_text())
        arm.setdefault("run", {})["seed"] = run_seed
        arm_path = tmp_path / f"arm{run_seed}.yaml"
        arm_path.write_text(yaml.safe_dump(arm))
        sub = tmp_path / f"s{run_seed}"
        sub.mkdir()
        study, path = _study(sub, num_trials=4, base=arm_path)
        rows = list(csv.DictReader((run_hpo(study, path).output_dir / "trials.csv").open()))
        outcomes.append([(r["run_seed"], r[LR]) for r in rows])
    assert outcomes[0] == outcomes[1] and len({s for s, _ in outcomes[0]}) == 4


def test_resuming_with_another_study_seed_is_refused(tmp_path):
    study, path = _study(tmp_path, num_trials=2)
    run_hpo(study, path)
    with pytest.raises(HPOSearchSpaceError, match="study_seed"):
        run_hpo(study.with_overrides(num_trials=3), path, seed=5)
