"""The 2026-12-01 naming-convention renames refuse the old spelling and name the new one."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin_response import ScannerTwinHrfSchema
from spectramr.config.schemas.data.split_domain import FewShotConfigSchema
from spectramr.config.schemas.hpo_study import HPOStudySchema
from spectramr.config.schemas.metrics import MetricsConfigSchema
from spectramr.config.schemas.training.disentangled import DisentangledConfigSchema


def test_few_shot_n_subjects_raises_naming_num_subjects() -> None:
    with pytest.raises(ValidationError, match="num_subjects"):
        FewShotConfigSchema(n_subjects=1, seed=0)
    assert FewShotConfigSchema(num_subjects=1, seed=0).num_subjects == 1


def test_undershoot_ratio_raises_naming_undershoot_fraction() -> None:
    with pytest.raises(ValidationError, match="undershoot_fraction"):
        ScannerTwinHrfSchema(undershoot_ratio=0.2)
    assert ScannerTwinHrfSchema(undershoot_fraction=0.2).undershoot_fraction == 0.2


def test_use_fno_epg_raises_naming_enable_fno_epg() -> None:
    with pytest.raises(ValidationError, match="enable_fno_epg"):
        DisentangledConfigSchema(use_fno_epg=False)


def test_study_n_trials_raises_naming_num_trials() -> None:
    raw = {"base": "a.yaml", "objective": {"metric": "m", "direction": "minimize"}}
    with pytest.raises(ValidationError, match="num_trials") as caught:
        HPOStudySchema.model_validate({**raw, "n_trials": 3})
    # The migration script rewrites arm configs, not study files; the message must not send
    # the user to it.
    assert "migrate_config_keys" not in str(caught.value)
    assert "Edit the key by hand" in str(caught.value)
    assert HPOStudySchema.model_validate({**raw, "num_trials": 3}).num_trials == 3


@pytest.mark.parametrize(
    "flag", ["compute_ghosting_ratio", "compute_ghosting_fraction", "compute_gsr"]
)
def test_every_ghosting_flag_raises_naming_the_one_metric_name(flag: str) -> None:
    with pytest.raises(ValidationError, match=r"metrics\.compute.*ghosting_ratio"):
        MetricsConfigSchema(**{flag: True})
    assert MetricsConfigSchema(compute=["ghosting_ratio"]).compute == ["ghosting_ratio"]
