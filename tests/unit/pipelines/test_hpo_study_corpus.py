"""Every study file under experiments/hpo validates against its base arm; nothing else lives there."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.application.hpo.study import resolve_study
from spectramr.config.schemas.hpo_study import HPOStudySchema
from tests.utils.corpus import tracked_yamls

HPO_DIR = Path(__file__).parents[3] / "experiments" / "hpo"
STUDIES = tracked_yamls(HPO_DIR, "*.hpo.yaml")


def test_there_are_studies_and_no_other_yaml_in_the_tree():
    assert STUDIES, "experiments/hpo holds no study file"
    stray = [p.name for p in HPO_DIR.rglob("*.y*ml") if not p.name.endswith(".hpo.yaml")]
    assert stray == [], f"not study files (a config 5.0 HPO file cannot load): {stray}"


@pytest.mark.parametrize("study_path", STUDIES, ids=lambda p: p.stem)
def test_study_validates_against_its_base_arm(study_path: Path, monkeypatch):
    monkeypatch.chdir(HPO_DIR.parents[1])  # `base:` paths are repo-relative
    study = HPOStudySchema.from_yaml(str(study_path))
    resolved = resolve_study(study, study_path)
    assert resolved.space, "a study with no searched parameter"
