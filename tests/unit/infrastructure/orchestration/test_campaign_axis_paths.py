"""The diffusion and GeoMamba-ULF topology campaigns plan, and every point resolves its swept value."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.orchestration.ablation_config_generator import (
    AblationConfigGenerator,
)

REPO = Path(__file__).resolve().parents[4]
DIFFUSION = REPO / "experiments" / "campaigns" / "diffusion_paradigm_comparison.yaml"
TOPOLOGY = REPO / "experiments" / "campaigns" / "geomamba_ulf_hpo_topology_weights.yaml"


def _plan(
    campaign: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[TrainingSettings]:
    monkeypatch.chdir(REPO)
    camp = CampaignConfigSchema.from_yaml(str(campaign))
    base = (camp.baseline_experiments or camp.experiments)[0].config
    paths = AblationConfigGenerator.generate(
        base_config_path=base,
        axes=camp.ablation_axes,
        output_dir=str(tmp_path),
        mode="grid",
    )
    return [TrainingSettings.from_yaml(p) for p in paths]


def test_diffusion_timesteps_axis_reads_the_ssot_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    camp = CampaignConfigSchema.from_yaml(str(DIFFUSION))
    assert [(a.config_path, a.values) for a in camp.ablation_axes] == [
        ("training.diffusion.timesteps", [100, 500, 1000])
    ]
    settings = _plan(DIFFUSION, tmp_path, monkeypatch)
    assert sorted(s.training.diffusion.timesteps for s in settings) == [100, 500, 1000]


def test_topology_weights_resolve_by_entry_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    camp = CampaignConfigSchema.from_yaml(str(TOPOLOGY))
    assert [a.config_path for a in camp.ablation_axes] == [
        "losses.image_losses[name=cubical_ph_w2].weight",
        "losses.image_losses[name=beltrami_diagnostic].weight",
    ]
    settings = _plan(TOPOLOGY, tmp_path, monkeypatch)
    assert len(settings) == 16
    pairs = sorted(
        (
            next(e.weight for e in s.losses.image_losses if e.name == "cubical_ph_w2"),
            next(e.weight for e in s.losses.image_losses if e.name == "beltrami_diagnostic"),
        )
        for s in settings
    )
    assert pairs == sorted(
        (ph, bel) for ph in [0.0, 0.05, 0.10, 0.20] for bel in [0.0, 0.025, 0.05, 0.10]
    )
    for s in settings:
        assert [e.name for e in s.losses.image_losses] == [
            "l1",
            "cubical_ph_w2",
            "beltrami_diagnostic",
        ]
        assert next(e.weight for e in s.losses.image_losses if e.name == "l1") == 10.0
