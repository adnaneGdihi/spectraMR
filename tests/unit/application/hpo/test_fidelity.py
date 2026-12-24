"""H3 fidelity pilot: the rank correlation that licenses a pruner (SPEC-LIFECYCLE-001)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import optuna
import pytest
import yaml
from pydantic import ValidationError

from spectramr.application.hpo.fidelity import (
    HPOFidelityError,
    refuse_pruner_without_pilot,
    write_fidelity_pilot,
)
from spectramr.application.hpo.study import ResolvedStudy, resolve_study
from spectramr.config.schemas.hpo_study import Fidelity, HPOStudySchema

optuna.logging.set_verbosity(optuna.logging.WARNING)
TEMPLATE = Path(__file__).parents[4] / "experiments/templates/comprehensive_config_template.yaml"
LR = {"dist": "loguniform", "low": 1.0e-5, "high": 1.0e-3}
STEPS = {"10": 0.4, "20": 0.9, "30": 0.95}


@pytest.fixture(scope="module")
def rs(tmp_path_factory) -> ResolvedStudy:
    path = tmp_path_factory.mktemp("study") / "s.hpo.yaml"
    raw = {
        "base": str(TEMPLATE),
        "objective": {"metric": "val_psnr", "direction": "maximize"},
        "max_iterations_per_trial": 50,
        "pruner": "median",
        "fidelity": {"pilot_report": "p.json", "min_resource": 20},
        "parameters": {"optimization.optimizer.learning_rate": LR},
    }
    path.write_text(yaml.safe_dump(raw))
    return resolve_study(HPOStudySchema.from_yaml(str(path)), path)


def _no_pruner(rs: ResolvedStudy, **kw) -> ResolvedStudy:
    return dataclasses.replace(rs, study=rs.study.model_copy(update={"pruner": "none", **kw}))


def _pilot(tmp_path: Path, rs: ResolvedStudy, *, n=10, steps=None, identity=None) -> Fidelity:
    ident = {k: v for k, v in rs.identity().items() if k != "pruner"}
    report = tmp_path / "fidelity_pilot.json"
    report.write_text(
        json.dumps(
            {
                "identity": identity if identity is not None else ident,
                "n_complete": n,
                "rho_by_step": steps if steps is not None else STEPS,
            },
            default=str,
        )
    )
    return Fidelity(pilot_report=report, min_resource=20)


def test_fidelity_defaults_and_is_frozen(tmp_path):
    cfg = Fidelity(pilot_report=tmp_path / "p.json", min_resource=5)
    assert (cfg.reduction_factor, cfg.min_spearman) == (3, 0.7)
    with pytest.raises(ValidationError):
        cfg.min_resource = 6  # type: ignore[misc]


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"min_resource": 0}, "min_resource"),
        ({"min_resource": 1, "reduction_factor": 1}, "reduction_factor"),
        ({"min_resource": 1, "min_spearman": 0.0}, "min_spearman"),
        ({"min_resource": 1, "min_spearman": 1.1}, "min_spearman"),
        ({"min_resource": 1, "typo": 1}, "typo"),
    ],
)
def test_fidelity_bounds_raise(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        Fidelity(pilot_report=tmp_path / "p.json", **kw)


def test_the_block_is_mounted_on_the_study_schema():
    assert "fidelity" in HPOStudySchema.model_fields


def test_a_pruner_without_a_pilot_is_refused(rs):
    with pytest.raises(HPOFidelityError, match="pilot"):
        refuse_pruner_without_pilot(rs, None)


def test_a_pilot_report_that_does_not_exist_is_refused(rs, tmp_path):
    cfg = Fidelity(pilot_report=tmp_path / "absent.json", min_resource=20)
    with pytest.raises(HPOFidelityError, match=r"absent\.json"):
        refuse_pruner_without_pilot(rs, cfg)


def test_rungs_the_pilot_never_logged_are_refused(rs, tmp_path):
    cfg = _pilot(tmp_path, rs, steps={"30": 0.95, "40": 0.97})  # first rung is 20
    with pytest.raises(HPOFidelityError, match="rung"):
        refuse_pruner_without_pilot(rs, cfg)


def test_a_pilot_from_another_base_sha_is_refused(rs, tmp_path):
    other = {**{k: v for k, v in rs.identity().items() if k != "pruner"}, "base_sha256": "0" * 64}
    with pytest.raises(HPOFidelityError, match="identity"):
        refuse_pruner_without_pilot(rs, _pilot(tmp_path, rs, identity=other))


def test_a_nan_rank_correlation_is_refused(rs, tmp_path):
    with pytest.raises(HPOFidelityError, match="nan"):
        refuse_pruner_without_pilot(rs, _pilot(tmp_path, rs, steps={"20": float("nan")}))


def test_a_rank_correlation_below_the_floor_is_refused(rs, tmp_path):
    with pytest.raises(HPOFidelityError, match=r"0\.7"):
        refuse_pruner_without_pilot(rs, _pilot(tmp_path, rs, steps={"20": 0.69}))


def test_a_pilot_of_nine_complete_trials_is_refused(rs, tmp_path):
    with pytest.raises(HPOFidelityError, match="10"):
        refuse_pruner_without_pilot(rs, _pilot(tmp_path, rs, n=9))


def test_a_fidelity_block_with_pruner_none_is_refused(rs, tmp_path):
    with pytest.raises(HPOFidelityError, match="none"):
        refuse_pruner_without_pilot(_no_pruner(rs), _pilot(tmp_path, rs))


def test_a_supporting_pilot_passes(rs, tmp_path):
    assert refuse_pruner_without_pilot(rs, _pilot(tmp_path, rs)) is None


def test_a_pilot_is_not_written_by_a_study_that_prunes(rs, tmp_path):
    with pytest.raises(HPOFidelityError, match="pruner"):
        write_fidelity_pilot(rs, tmp_path / "fidelity_pilot.json")


def test_the_pilot_is_written_from_a_finished_study_and_then_licenses_the_pruner(rs, tmp_path):
    from spectramr.infrastructure.hpo.optuna_backend import create_study

    pilot_study = _no_pruner(rs, fidelity=None)
    pilot_study = dataclasses.replace(pilot_study, storage=f"journal:{tmp_path / 'j.log'}")
    study = create_study(
        "s", ["maximize"], "random", seed=0, pruner="none", storage=pilot_study.storage
    )

    def objective(trial):
        q = trial.suggest_float("q", 0.0, 1.0)
        for step in (10, 20, 30):
            trial.report(q + 0.01 * step, step)  # early value ranks like the final one
        return q + 0.3

    study.optimize(objective, n_trials=10)
    out = write_fidelity_pilot(pilot_study, tmp_path / "fidelity_pilot.json")
    report = json.loads(out.read_text())
    assert set(report) == {"identity", "n_complete", "rho_by_step"}
    assert report["n_complete"] == 10 and report["rho_by_step"]["20"] == pytest.approx(1.0)
    fid = Fidelity(pilot_report=out, min_resource=20)
    assert refuse_pruner_without_pilot(rs, fid) is None
