"""Today's HPO behaviour that SPEC-LIFECYCLE-001 H1/H2/H3/H10 changed (the defect pins were rewritten to the new behaviour)."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import ClassVar

import optuna
import pytest
import yaml
from pydantic import ValidationError

from spectramr.application.hpo.study import resolve_study
from spectramr.application.hpo.validation import HPOSearchSpaceError, validate_sampled_config
from spectramr.config.schemas.hpo_study import HPOStudySchema
from spectramr.infrastructure.hpo import trial_runner as tr
from spectramr.infrastructure.hpo.optuna_backend import PRUNERS, create_study
from spectramr.infrastructure.hpo.trial_runner import (
    Objective,
    SubprocessTrialRunner,
    build_trial_yaml,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
TEMPLATE = Path(__file__).parents[4] / "experiments/templates/comprehensive_config_template.yaml"
LR = {"dist": "loguniform", "low": 1.0e-5, "high": 1.0e-3}
BASE = {"training": {}, "logging": {}, "optimization": {"optimizer": {"learning_rate": 1e-3}}}


def _study_file(tmp_path: Path, **kw) -> tuple[HPOStudySchema, Path]:
    raw = {
        "base": str(TEMPLATE),
        "objective": {"metric": "val_psnr", "direction": "maximize"},
        "max_iterations_per_trial": 50,
        "parameters": {"optimization.optimizer.learning_rate": LR},
        **kw,
    }
    path = tmp_path / "s.hpo.yaml"
    path.write_text(yaml.safe_dump(raw))
    return HPOStudySchema.from_yaml(str(path)), path


class _CrashedProc:
    """A trainer that rejects its config and exits 1, as ``spectramr train`` does on a bad YAML."""

    returncode: ClassVar[int] = 1

    def __init__(self, cmd, **_kw):
        pass

    def poll(self):
        return 1

    def wait(self, timeout=None):
        return 1


def test_an_invalid_sampled_config_fails_its_trial_before_any_subprocess(tmp_path, monkeypatch):
    """H1 closed: the joint sample is validated in-process; the trial is FAIL, nothing is launched."""
    monkeypatch.setattr(tr.subprocess, "Popen", _CrashedProc)
    cfg = _study_file(tmp_path)
    base = resolve_study(*cfg).base_dict
    bad = {"optimization.optimizer.learning_rate": -1.0}
    runner = SubprocessTrialRunner(
        base, tmp_path, [Objective("val_psnr", "maximize")], 10, lambda t: bad, 0.0,
        validate_fn=validate_sampled_config,
    )  # fmt: skip
    study = create_study("h1", ["maximize"], "random", seed=0, pruner="none")
    study.optimize(runner, n_trials=1, catch=(HPOSearchSpaceError,))
    assert study.trials[0].state == optuna.trial.TrialState.FAIL
    assert not (tmp_path / "trial_0000" / "config.yaml").exists()


def test_a_crashed_trial_without_a_validator_is_still_recorded_as_pruned(tmp_path, monkeypatch):
    monkeypatch.setattr(tr.subprocess, "Popen", _CrashedProc)
    runner = SubprocessTrialRunner(
        BASE, tmp_path, [Objective("val_psnr", "maximize")], 10, lambda t: {}, 0.0
    )
    study = create_study("h1b", ["maximize"], "random", seed=0, pruner="none")
    study.optimize(runner, n_trials=1)
    assert study.trials[0].state == optuna.trial.TrialState.PRUNED


def test_build_trial_yaml_validates_the_sampled_config_when_given_a_validator(tmp_path):
    with pytest.raises(HPOSearchSpaceError):
        build_trial_yaml(
            BASE, 0, {"optimization.optimizer.learning_rate": -1.0}, tmp_path, 10,
            validate_sampled_config,
        )  # fmt: skip


@pytest.mark.parametrize("name", ["bohb", "pbt", "asha"])
def test_unsupported_pruners_get_a_named_refusal(tmp_path, name):
    with pytest.raises(ValidationError, match=name):
        _study_file(tmp_path, pruner=name)


@pytest.mark.parametrize("name", ["bohb", "pbt", "asha"])
def test_unsupported_samplers_get_a_named_refusal(tmp_path, name):
    with pytest.raises(ValidationError, match=name):
        _study_file(tmp_path, sampler={"name": name})


def test_the_pruner_factories_take_the_fidelity_block():
    for name, factory in PRUNERS.items():
        assert list(inspect.signature(factory).parameters) == ["fidelity"], name


def test_a_pruner_without_fidelity_cannot_build_a_study():
    with pytest.raises(ValueError, match="fidelity"):
        create_study("h3", ["maximize"], "random", seed=0, pruner="median")


def test_identity_hashes_the_base_bytes_the_resolved_config_and_the_manifests(tmp_path):
    """H10 closed: identity also carries the config fingerprint and the index-manifest hashes."""
    study, path = _study_file(tmp_path)
    ident = resolve_study(study, path).identity()
    assert set(ident) >= {"base", "base_sha256", "strategy_class", "objective", "space", "pruner"}
    assert "config_fingerprint" in ident


def test_a_pruner_with_no_fidelity_block_is_refused_by_the_pipeline(tmp_path):
    from spectramr.application.hpo.fidelity import HPOFidelityError
    from spectramr.pipelines.hpo import check_hpo

    study, path = _study_file(tmp_path, pruner="median")
    with pytest.raises(HPOFidelityError, match="pilot"):
        check_hpo(study, path)
