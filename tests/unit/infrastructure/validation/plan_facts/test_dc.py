"""``dc_fact``: the off-grid flag is the arm's registered forward process, and the plan accepts it."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.plan_facts.dc import dc_fact

ROOT = Path(__file__).resolve().parents[5] / "experiments/inprogress/kspace_filling"


def _fact(name: str):
    return dc_fact(TrainingSettings.from_yaml(str(ROOT / name)))


@pytest.mark.parametrize(
    "name",
    [
        "experiment_11_kspace_cold_diffusion_radial.yaml",
        "experiment_11_kspace_cold_diffusion_spiral.yaml",
    ],
)
def test_an_off_grid_arm_is_planned_with_its_off_grid_method(name: str) -> None:
    fact = _fact(name)
    assert fact.off_grid is True and fact.declared == "nufft_sample"
    assert fact.refusal is None and fact.plan[0] == "nufft_sample"


def test_a_grid_arm_is_planned_on_the_grid() -> None:
    fact = _fact("experiment_11_kspace_cold_diffusion.yaml")
    assert fact.off_grid is False and fact.refusal is None
