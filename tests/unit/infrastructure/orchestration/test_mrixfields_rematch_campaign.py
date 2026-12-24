"""The MRIxFields rematch campaign's seed axis plans, and every point resolves run.seed."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.orchestration.ablation_config_generator import (
    AblationConfigGenerator,
)

REPO = Path(__file__).resolve().parents[4]
CAMPAIGN = REPO / "experiments" / "campaigns" / "mrixfields2026_rematch.yaml"


def test_the_seed_axis_points_at_run_seed() -> None:
    camp = CampaignConfigSchema.from_yaml(str(CAMPAIGN))
    assert [(a.config_path, a.values) for a in camp.ablation_axes] == [("run.seed", [42, 43, 44])]


def test_every_seed_point_plans_and_resolves_run_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO)
    camp = CampaignConfigSchema.from_yaml(str(CAMPAIGN))
    base = (camp.baseline_experiments or camp.experiments)[0].config
    paths = AblationConfigGenerator.generate(
        base_config_path=base,
        axes=camp.ablation_axes,
        output_dir=str(tmp_path),
        mode="grid",
    )
    seeds = sorted(TrainingSettings.from_yaml(p).run.seed for p in paths)
    assert seeds == [42, 43, 44]
