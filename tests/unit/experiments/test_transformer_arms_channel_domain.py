"""Transformer arms that load one RSS image build one-channel networks and score it as loaded."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.utils.corpus import tracked_yamls

_ROOT = Path(__file__).resolve().parents[3] / "experiments"
_ARMS = tracked_yamls(_ROOT / "inprogress" / "transformers", "experiment_20_*.yaml")


@pytest.mark.parametrize("arm", _ARMS, ids=lambda p: p.stem)
def test_model_critic_and_target_share_the_loaded_image_domain(arm: Path) -> None:
    cfg = yaml.safe_load(arm.read_text())
    assert cfg["data"]["coils"]["processing_mode"] == "rss_image"
    model = cfg["model"]
    assert model["in_channels"] == model["out_channels"] == 1
    critic = model.get("discriminator_component")
    assert critic is None or critic["kwargs"]["in_channels"] == 1
    assert cfg["data"]["domain"]["target_channels"] == 1
    assert not (cfg.get("adapters") or {}).get("pre_loss_target")
    assert "output_transform" not in cfg["validation"]["scoring"]
