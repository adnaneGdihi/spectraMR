"""H5 test-site protection (SPEC-LIFECYCLE-001)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from spectramr.application.hpo.site_guard import (
    HPOTestSiteLeak,
    check_trial_split_sites,
    refuse_test_site_exposure,
)
from spectramr.application.hpo.study import ResolvedStudy, resolve_study
from spectramr.application.hpo.validation import HPOSearchSpaceError
from spectramr.config.schemas.hpo_study import HPOStudySchema
from spectramr.data.splits.site_split import SITE_RESOLVER, SplitSitesStamp

TEMPLATE = Path(__file__).parents[4] / "experiments/templates/comprehensive_config_template.yaml"
LR = {"dist": "loguniform", "low": 1.0e-5, "high": 1.0e-3}


@pytest.fixture(scope="module")
def rs(tmp_path_factory) -> ResolvedStudy:
    path = tmp_path_factory.mktemp("study") / "s.hpo.yaml"
    raw = {
        "base": str(TEMPLATE),
        "objective": {"metric": "val_psnr", "direction": "maximize"},
        "max_iterations_per_trial": 50,
        "parameters": {"optimization.optimizer.learning_rate": LR},
    }
    path.write_text(yaml.safe_dump(raw))
    return resolve_study(HPOStudySchema.from_yaml(str(path)), path)


def _with_base(rs: ResolvedStudy, **data) -> ResolvedStudy:
    base = json.loads(json.dumps(rs.base_dict))
    for dotted, value in data.items():
        node = base
        *head, leaf = dotted.split(".")
        for key in head:
            node = node.setdefault(key, {})
        node[leaf] = value
    return dataclasses.replace(rs, base_dict=base)


def _stamp(train, val, test) -> SplitSitesStamp:
    return {
        "train": train,
        "val": val,
        "test": test,
        "declared_test_sites": ["test_x"],
        "holdout_site": ["hosp_b"],
        "resolver": SITE_RESOLVER,
    }


# --- declarations (green) ------------------------------------------------------------------


def test_the_error_type_has_its_base():
    assert issubclass(HPOTestSiteLeak, RuntimeError)




# --- H5: test sites invisible to the tuner -------------------------------------------------


def test_a_base_arm_with_a_test_index_is_refused(rs):
    with pytest.raises(HPOSearchSpaceError, match="test_index_path"):
        refuse_test_site_exposure(_with_base(rs, **{"data.source.test_index_path": "t.json"}))


def test_a_base_arm_with_test_pass_set_is_refused(rs):
    with pytest.raises(HPOSearchSpaceError, match="test_pass"):
        refuse_test_site_exposure(_with_base(rs, **{"data.source.test_pass": "infer"}))


@pytest.mark.parametrize("path", ["data.split.holdout_site", "data.source.index_path"])
def test_a_search_path_under_the_split_or_source_is_refused(rs, path):
    searched = dataclasses.replace(rs, space={**rs.space, path: rs.space[next(iter(rs.space))]})
    with pytest.raises(HPOSearchSpaceError, match=r"data\.(split|source)"):
        refuse_test_site_exposure(searched)


def test_a_test_site_that_is_the_validation_site_is_refused(rs):
    arm = _with_base(
        rs, **{"data.split.test_sites": ["hosp_b"], "data.split.holdout_site": "hosp_b"}
    )
    with pytest.raises(HPOSearchSpaceError, match="hosp_b"):
        refuse_test_site_exposure(arm)


def test_a_test_site_that_is_a_train_site_is_refused(rs):
    arm = _with_base(
        rs, **{"data.split.test_sites": ["hosp_a"], "data.split.train_sites": ["hosp_a", "hosp_c"]}
    )
    with pytest.raises(HPOSearchSpaceError, match="hosp_a"):
        refuse_test_site_exposure(arm)


def test_a_loso_base_arm_with_no_test_sites_is_refused(rs):
    arm = _with_base(rs, **{"data.split.type": "loso", "data.split.holdout_site": "hosp_b"})
    with pytest.raises(HPOSearchSpaceError, match="test_sites"):
        refuse_test_site_exposure(arm)


def test_a_clean_loso_arm_passes(rs):
    arm = _with_base(
        rs,
        **{
            "data.split.type": "loso",
            "data.split.holdout_site": "hosp_b",
            "data.split.test_sites": ["hosp_c"],
        },
    )
    assert refuse_test_site_exposure(arm) is None


def test_a_trial_whose_train_split_saw_the_test_site_is_a_leak(tmp_path):
    trial = tmp_path / "trial_0003"
    trial.mkdir()
    (trial / "split_sites.json").write_text(
        json.dumps(_stamp(["hosp_a", "test_x"], ["hosp_b"], []))
    )
    with pytest.raises(HPOTestSiteLeak, match="test_x"):
        check_trial_split_sites(trial, ["test_x"])


def test_a_trial_whose_validation_split_saw_the_test_site_is_a_leak(tmp_path):
    (tmp_path / "split_sites.json").write_text(json.dumps(_stamp(["hosp_a"], ["TEST_X"], [])))
    with pytest.raises(HPOTestSiteLeak, match="test_x"):
        check_trial_split_sites(tmp_path, ["test_x"])


def test_a_trial_with_no_split_record_cannot_be_shown_clean(tmp_path):
    with pytest.raises(HPOTestSiteLeak, match=r"split_sites\.json"):
        check_trial_split_sites(tmp_path, ["test_x"])


def test_a_clean_trial_passes(tmp_path):
    (tmp_path / "split_sites.json").write_text(
        json.dumps(_stamp(["hosp_a"], ["hosp_b"], ["test_x"]))
    )
    assert check_trial_split_sites(tmp_path, ["test_x"]) is None
