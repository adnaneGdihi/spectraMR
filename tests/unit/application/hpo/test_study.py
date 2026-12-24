"""Resolving a study: the user's parameters are the space; defaults only when asked for."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from spectramr.application.hpo.study import (
    ResolvedStudy,
    check_resume,
    refuse_prefix_trials,
    resolve_study,
    study_identity_extras,
)
from spectramr.application.hpo.validation import HPOSearchSpaceError
from spectramr.config.schemas.hpo_study import HPOStudySchema
from spectramr.config.schemas.seeds import RunSeedsSchema
from spectramr.core.seeding import SEED_RULE_VERSION

TEMPLATE = Path(__file__).parents[4] / "experiments/templates/comprehensive_config_template.yaml"
LR = {"dist": "loguniform", "low": 1.0e-5, "high": 1.0e-3}


def _study(tmp_path: Path, name="s.hpo.yaml", base: Path = TEMPLATE, **kw):
    raw = {
        "base": str(base),
        "objective": {"metric": "val_psnr", "direction": "maximize"},
        "max_iterations_per_trial": 50,
        **kw,
    }
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw))
    return HPOStudySchema.from_yaml(str(path)), path


def test_the_space_is_exactly_the_users_parameters(tmp_path):
    study, path = _study(tmp_path, parameters={"optimization.optimizer.learning_rate": LR})
    rs = resolve_study(study, path)
    assert list(rs.space) == ["optimization.optimizer.learning_rate"]


def test_space_default_is_opt_in_and_parameters_replace_a_default_range(tmp_path):
    study, path = _study(
        tmp_path, space="default", parameters={"optimization.optimizer.learning_rate": LR}
    )
    space = resolve_study(study, path).space
    assert "optimization.optimizer.weight_decay" in space
    assert space["optimization.optimizer.learning_rate"].high == 1.0e-3


def test_an_empty_space_names_what_is_missing(tmp_path):
    study, path = _study(tmp_path)
    with pytest.raises(HPOSearchSpaceError, match=r"add `parameters`, or `space: default`"):
        resolve_study(study, path)


def test_a_missing_base_arm_says_what_to_set(tmp_path):
    study, path = _study(tmp_path, base=tmp_path / "nope.yaml", parameters={"a.b": LR})
    with pytest.raises(HPOSearchSpaceError, match="set `base`"):
        resolve_study(study, path)


def test_a_declared_direction_that_contradicts_the_metric_registry_is_refused(tmp_path):
    study, path = _study(
        tmp_path,
        objective={"metric": "val_loss", "direction": "maximize"},
        parameters={"optimization.optimizer.learning_rate": LR},
    )
    with pytest.raises(HPOSearchSpaceError, match="Set `direction: minimize`"):
        resolve_study(study, path)


def test_an_epoch_bounded_base_needs_a_declared_trial_budget(tmp_path):
    _, path = _study(tmp_path, parameters={"optimization.optimizer.learning_rate": LR})
    raw = yaml.safe_load(path.read_text())
    del raw["max_iterations_per_trial"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(HPOSearchSpaceError, match="max_iterations_per_trial"):
        resolve_study(HPOStudySchema.from_yaml(str(path)), path)


def test_manifest_records_effective_controls_and_which_were_defaulted(tmp_path):
    study, path = _study(
        tmp_path, num_trials=7, parameters={"optimization.optimizer.learning_rate": LR}
    )
    m = resolve_study(study, path).manifest()
    eff = m["effective_controls"]
    assert (
        eff["num_trials"] == 7
        and eff["pruner"] == "none"
        and eff["sampler"] == {"name": "tpe"}
    )
    assert eff["storage"].startswith("journal:") and eff["output_dir"].endswith("hpo/s")
    assert "pruner" in m["controls_defaulted"] and "num_trials" not in m["controls_defaulted"]
    json.dumps(m, default=str)


def test_resume_refuses_a_changed_space_but_not_a_changed_budget(tmp_path):
    study, path = _study(tmp_path, parameters={"optimization.optimizer.learning_rate": LR})
    old = resolve_study(study, path).manifest()
    bigger = study.with_overrides(num_trials=99, timeout_hours=2.0)
    check_resume(resolve_study(bigger, path).manifest(), old)  # budget only: fine
    changed = {"optimization.optimizer.learning_rate": {**LR, "high": 2.0e-3}}
    study2, path2 = _study(tmp_path, parameters=changed)
    with pytest.raises(HPOSearchSpaceError, match="changed: space"):
        check_resume(resolve_study(study2, path2).manifest(), old)


# --- SPEC-LIFECYCLE-001 H10: identity covers the resolved config and the index manifests ----


def _with_manifest(tmp_path, content):
    study, path = _study(tmp_path, parameters={"optimization.optimizer.learning_rate": LR})
    rs = resolve_study(study, path)
    manifest = tmp_path / "index.json"
    manifest.write_text(content)
    settings = rs.settings.model_copy(deep=True)
    object.__setattr__(settings.data.source, "index_path", str(manifest))
    return rs, settings, manifest


def test_the_identity_extras_carry_the_config_fingerprint(tmp_path):
    study, path = _study(tmp_path, parameters={"optimization.optimizer.learning_rate": LR})
    rs = resolve_study(study, path)
    assert study_identity_extras(rs.settings)["config_fingerprint"]
    assert {"config_fingerprint"} <= set(rs.identity())


def test_the_identity_changes_when_an_index_manifest_changes(tmp_path):
    _, settings, manifest = _with_manifest(tmp_path, '{"records": [1]}')
    before = study_identity_extras(settings)
    assert before["manifest_sha256:index_path"]
    manifest.write_text('{"records": [1, 2]}')
    assert study_identity_extras(settings) != before


def test_a_resumed_study_with_a_changed_manifest_identity_raises(tmp_path):
    rs, settings, manifest = _with_manifest(tmp_path, '{"records": [1]}')
    stored = {"identity": {**rs.identity(), **study_identity_extras(settings)}}
    manifest.write_text('{"records": [1, 2]}')
    new = {"identity": {**rs.identity(), **study_identity_extras(settings)}}
    with pytest.raises(HPOSearchSpaceError, match="different study"):
        check_resume(new, stored)


def test_a_study_created_without_the_manifest_file_is_refused_when_resumed_where_it_exists(tmp_path):
    rs, settings, manifest = _with_manifest(tmp_path, '{"records": [1]}')
    manifest.rename(tmp_path / "gone.json")
    stored = {"identity": {**rs.identity(), **study_identity_extras(settings)}}
    assert stored["identity"]["manifest_sha256:index_path"] is None
    (tmp_path / "gone.json").rename(manifest)
    new = {"identity": {**rs.identity(), **study_identity_extras(settings)}}
    with pytest.raises(HPOSearchSpaceError, match="manifest_sha256:index_path"):
        check_resume(new, stored)


def test_prefix_trials_refuse_by_manifest_or_stored_direction_and_an_empty_study_passes():
    ok = {"stored_directions": ["maximize"], "has_manifest": True, "declared": ["maximize"]}
    refuse_prefix_trials("s", n_trials=0, **{**ok, "has_manifest": False})
    refuse_prefix_trials("s", n_trials=3, **ok)
    with pytest.raises(HPOSearchSpaceError, match="study 's'"):
        refuse_prefix_trials("s", n_trials=3, **{**ok, "has_manifest": False})
    with pytest.raises(HPOSearchSpaceError, match="stored directions"):
        refuse_prefix_trials("s", n_trials=3, **{**ok, "stored_directions": ["minimize"]})


def _resolved(arm_hpo_seed=None, arm_run_seed=1) -> ResolvedStudy:
    study = SimpleNamespace()
    settings = SimpleNamespace(
        run=SimpleNamespace(seed=arm_run_seed, seeds=RunSeedsSchema(hpo_study=arm_hpo_seed))
    )
    return ResolvedStudy(study, None, None, {}, settings, object, {}, 1, None, "")  # type: ignore[arg-type]


def test_the_study_seed_is_the_arms_hpo_study_key_else_zero() -> None:
    assert _resolved(9).study_seed == (9, "run.seeds.hpo_study")
    assert _resolved().study_seed == (0, "default")


def test_changing_the_arms_run_seed_changes_no_trial_seed() -> None:
    one, two = _resolved(9, arm_run_seed=1), _resolved(9, arm_run_seed=2)
    assert one.plan.stream("hpo_study", 0) == two.plan.stream("hpo_study", 0)
    assert [one.plan.stream("hpo_trial", n) for n in range(4)] == [
        two.plan.stream("hpo_trial", n) for n in range(4)
    ]


def test_trial_seeds_follow_the_study_seed_and_the_trial_number() -> None:
    a, b = _resolved(3), _resolved(4)
    seeds = [a.plan.stream("hpo_trial", n) for n in range(4)]
    assert len(set(seeds)) == 4
    assert seeds != [b.plan.stream("hpo_trial", n) for n in range(4)]


def test_the_manifest_stamps_the_study_seed_and_rule_version() -> None:
    record = _resolved(9).seed_record()
    assert record["study"] == 9 and record["source"] == "run.seeds.hpo_study"
    assert record["rule_version"] == SEED_RULE_VERSION
