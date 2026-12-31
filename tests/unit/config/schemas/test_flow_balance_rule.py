"""Planted: a best model chosen by a mass balance that the true flow of the vessel does not keep."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytest.importorskip("spectramr_io.vessel_wall", reason="needs a spectramr_io with walls that move")

from spectramr.config.settings import TrainingSettings

ARMS = Path("experiments/inprogress/scanner_twin")


def _load(tmp_path: Path, arm: str, physics: dict | None, metric: str) -> TrainingSettings:
    declared = yaml.safe_load((ARMS / f"scanner_twin_flow4d_{arm}.yaml").read_text())
    declared["metrics"]["best_metric_name"] = metric
    if physics is not None:
        declared["data"]["scanner_twin"]["phase_contrast"]["vessel_physics"] = physics
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(declared))
    return TrainingSettings.from_yaml(str(path))


@pytest.mark.parametrize("metric", ["val_mass_conservation", "val_mass_conservation_div_projected"])
@pytest.mark.parametrize(
    ("physics", "why"),
    [({"branching": True}, "branches"), ({"walls": True}, "walls take"), ({"walls": {"aorta": 0.1}}, "walls take")],
)  # fmt: skip
def test_an_aorta_that_loses_blood_has_no_balance(tmp_path, physics, why, metric):
    with pytest.raises(ValueError, match=f"{metric} is not defined for the aorta.*{why}"):
        _load(tmp_path, "aorta_physiology", physics, metric)
    _load(tmp_path, "aorta_physiology", physics, "val_velocity_rmse_roi")


def test_the_csf_of_a_slab_has_no_balance(tmp_path):
    declared = yaml.safe_load((ARMS / "scanner_twin_flow4d_brain.yaml").read_text())
    declared["metrics"]["best_metric_name"] = "val_mass_conservation"
    row = declared["data"]["scanner_twin"]["phase_contrast"]
    row.pop("speed_scale", None)
    row["csf"] = {}
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(declared))
    with pytest.raises(ValueError, match=r"for the CSF .*falls with the height.*phase_contrast\.csf"):
        TrainingSettings.from_yaml(str(path))


def test_a_vessel_that_keeps_its_blood_has_one(tmp_path):
    _load(tmp_path, "aorta_physiology", {"branching": False}, "val_mass_conservation")
    _load(tmp_path, "willis", None, "val_mass_conservation")  # the sinus is no part of its net
