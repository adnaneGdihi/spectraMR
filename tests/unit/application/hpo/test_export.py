"""Exporting a study's chosen trial as an arm: which trial, and what the arm contains."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from spectramr.application.hpo.export import export_best_arm, pick_trial
from spectramr.application.hpo.validation import HPOSearchSpaceError
from spectramr.config.schemas.hpo_study import Objective, Select

TEMPLATE = Path(__file__).parents[4] / "experiments/templates/comprehensive_config_template.yaml"
LR = "optimization.optimizer.learning_rate"
MAX, MIN = Objective(metric="a", direction="maximize"), Objective(metric="b", direction="minimize")


def _t(n, *values):
    return SimpleNamespace(number=n, values=list(values), params={LR: 1e-4 * (n + 1)})


def test_a_single_objective_exports_its_best_trial_in_the_right_direction():
    ts = [_t(0, 1.0), _t(1, 5.0), _t(2, 3.0)]
    assert pick_trial(ts, [], [MAX], None, None).number == 1
    assert pick_trial(ts, [], [Objective(metric="a", direction="minimize")], None, None).number == 0


def test_several_objectives_without_a_rule_do_not_guess():
    ts = [_t(0, 1.0, 2.0), _t(1, 2.0, 3.0)]
    with pytest.raises(HPOSearchSpaceError, match=r"select: \{metric.*--trial N.*\[0, 1\]"):
        pick_trial(ts, ts, [MAX, MIN], None, None)


def test_select_takes_the_best_on_that_metric_within_the_front_only():
    front = [_t(0, 1.0, 1.0), _t(1, 2.0, 2.0)]
    outside = _t(2, 9.0, 0.1)  # would win on both metrics, but is not on the front passed in
    ts = [*front, outside]
    assert pick_trial(ts, front, [MAX, MIN], Select(metric="a"), None).number == 1
    assert pick_trial(ts, front, [MAX, MIN], Select(metric="b"), None).number == 0


def test_an_explicit_trial_must_be_a_complete_one():
    ts = [_t(0, 1.0), _t(3, 2.0)]
    assert pick_trial(ts, [], [MAX], None, 0).number == 0
    with pytest.raises(HPOSearchSpaceError, match=r"trial 2 is not a COMPLETE.*\[0, 3\]"):
        pick_trial(ts, [], [MAX], None, 2)
    with pytest.raises(HPOSearchSpaceError, match="no COMPLETE trial"):
        pick_trial([], [], [MAX], None, None)


def _base() -> dict:
    return yaml.safe_load(TEMPLATE.read_text())


def test_the_export_keeps_the_base_budget_loads_and_differs_only_where_searched(tmp_path):
    base = _base()
    dest = export_best_arm(
        base, {LR: 3e-4}, tmp_path / "tuned_arm.yaml", ["from study s", "trial 4"]
    )
    text = dest.read_text()
    assert text.startswith("# from study s\n# trial 4\n")
    out = yaml.safe_load(text)
    assert out["training"]["max_iterations"] == base["training"]["max_iterations"]
    assert out["optimization"]["optimizer"]["learning_rate"] == 3e-4
    assert out["metadata"]["name"] == "tuned_arm" and "output_dir" not in out["training"]
    # nothing else moved
    out["optimization"]["optimizer"]["learning_rate"] = base["optimization"]["optimizer"][
        "learning_rate"
    ]
    out["metadata"]["name"] = base["metadata"]["name"]
    out["training"]["output_dir"] = base["training"]["output_dir"]
    assert out == base


def test_an_existing_destination_and_one_outside_inprogress_are_refused(tmp_path):
    (tmp_path / "x.yaml").write_text("a: 1\n")
    with pytest.raises(HPOSearchSpaceError, match="already exists"):
        export_best_arm(_base(), {}, tmp_path / "x.yaml", [])
    with pytest.raises(HPOSearchSpaceError, match="rule 11"):
        export_best_arm(_base(), {}, tmp_path / "y.yaml", [], under=tmp_path / "inprogress")
    assert not (tmp_path / "y.yaml").exists()


def test_values_that_make_the_arm_unloadable_raise_and_write_nothing(tmp_path):
    with pytest.raises(HPOSearchSpaceError, match="does not load"):
        export_best_arm(_base(), {"optimization.optimizer.beta2": 1.5}, tmp_path / "z.yaml", [])
    assert not (tmp_path / "z.yaml").exists()
