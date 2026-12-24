"""The study-file schema: strict spelling, documented defaults, overrides that re-validate."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.hpo_study import HPOStudySchema

OBJ = {"metric": "val_psnr", "direction": "maximize"}
LR = {"dist": "loguniform", "low": 1.0e-5, "high": 1.0e-3}


def _study(**kw) -> dict:
    return {
        "base": "arm.yaml",
        "objective": OBJ,
        "parameters": {"optimization.optimizer.learning_rate": LR},
        **kw,
    }


def test_the_minimal_study_is_base_objective_and_parameters():
    s = HPOStudySchema.model_validate(_study())
    assert s.space is None  # no implicit default space
    assert (s.num_trials, s.sampler.name, s.pruner) == (20, "tpe", "none")
    assert s.timeout_hours is None and s.storage is None and s.output_dir is None
    assert [o.metric for o in s.objective] == ["val_psnr"]


def test_objective_takes_a_mapping_or_a_list():
    s = HPOStudySchema.model_validate(
        _study(objective=[OBJ, {"metric": "val_loss", "direction": "minimize"}])
    )
    assert len(s.objective) == 2


@pytest.mark.parametrize(
    "param, match",
    [
        ({"dist": "uniform", "low": "1e-5", "high": 1.0}, "write `1.0e-05`"),
        ({"dist": "int_uniform", "low": 2.5, "high": 5}, "whole numbers"),
        ({"dist": "int_uniform", "low": True, "high": 5}, "whole numbers"),
        ({"low": 0.0, "high": 1.0}, "discriminator"),
        ({"dist": "loguniform", "low": 0, "high": 1}, "low > 0"),
        ({"dist": "uniform", "low": 2.0, "high": 1.0}, "must be below high"),
        ({"dist": "categorical", "choices": []}, "choices is empty"),
        ({"dist": "categorical", "choices": [1, "a"]}, "mix types"),
        ({"dist": "uniform", "low": 0.0, "high": 1.0, "kind": "uniform"}, "Extra inputs"),
        ({"dist": "pareto", "low": 0.0, "high": 1.0}, "does not match any"),
    ],
)
def test_a_misspelled_parameter_is_refused(param, match):
    """PLANTED: each is a spelling the old loader accepted or silently coerced."""
    with pytest.raises(ValidationError, match=match):
        HPOStudySchema.model_validate(_study(parameters={"a.b": param}))


@pytest.mark.parametrize(
    "kw",
    [
        {"sampler": {"name": "nsga2"}},
        {"pruner": "threshold"},
        {"num_trials": 0},
        {"n_jobs": 2},
        {"space": "none"},
        {"objective": [OBJ, OBJ]},
        {"select": {"metric": "val_psnr"}},  # one objective: nothing to select from
        {
            "objective": [OBJ, {"metric": "val_loss", "direction": "minimize"}],
            "select": {"metric": "val_ssim"},
        },
        {"objective": [OBJ, {"metric": "val_loss", "direction": "minimize"}], "pruner": "median"},
    ],
)
def test_an_unknown_or_incoherent_control_is_refused(kw):
    with pytest.raises(ValidationError):
        HPOStudySchema.model_validate(_study(**kw))


def test_overrides_revalidate_and_keep_defaults_visible():
    s = HPOStudySchema.model_validate(_study(num_trials=40))
    t = s.with_overrides(num_trials=5, output_dir="out")
    assert (t.num_trials, t.output_dir) == (5, "out")
    assert "pruner" not in t.model_fields_set  # a defaulted control stays defaulted
    with pytest.raises(ValidationError):
        s.with_overrides(num_trials=0)
    assert s.with_overrides(timeout_hours=None).num_trials == 40


def test_select_names_one_of_several_objectives():
    s = HPOStudySchema.model_validate(
        _study(
            objective=[OBJ, {"metric": "val_loss", "direction": "minimize"}],
            select={"metric": "val_loss"},
        )
    )
    assert s.select.metric == "val_loss"


def test_the_retired_sampler_seed_names_its_replacement():
    with pytest.raises(ValidationError, match=r"run\.seeds\.hpo_study"):
        HPOStudySchema.model_validate(_study(sampler={"name": "tpe", "seed": 3}))


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"pruner": "bohb"}, "bohb is not supported"),
        ({"pruner": "asha"}, "write `successive_halving`"),
        ({"sampler": {"name": "pbt"}}, "pbt is not supported"),
        ({"fidelity": {"pilot_report": "p.json", "min_resource": 0}}, "min_resource"),
        ({"fidelity": {"pilot_report": "p.json", "min_resource": 5, "rf": 3}}, "rf"),
    ],
)
def test_named_tuner_refusals_and_a_closed_fidelity_block(kw, match):
    with pytest.raises(ValueError, match=match):
        HPOStudySchema.model_validate({"base": "b.yaml", "objective": OBJ, **kw})
