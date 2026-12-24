"""The multi-contrast wrappers' flat child spellings are refused in YAML and lifted from snapshots.

Planted: ``base_model_name`` + ``base_model_kwargs`` (the dict spread), and a flat ``backbone``
mapping whose ``type`` key stays (the slot key is the legacy key), with and without the type.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.model_kwarg_relocations import misplaced_model_kwargs
from spectramr.infrastructure.builders.model_kwarg_snapshot_lift import (
    relocate_snapshot_model_kwargs,
)

_ROOT = Path(__file__).resolve().parents[4] / "experiments/inprogress/multi_contrast"
_CF = "exp_counterfactual_healthy.yaml"
_LD = "exp_latent_diffusion_residual.yaml"


def _declared(arm: str) -> dict:
    settings = TrainingSettings.from_yaml(_ROOT / arm)
    return json.loads(json.dumps(settings.model_dump(mode="json", exclude_unset=True)))


def _lift(declared: dict) -> dict:
    return relocate_snapshot_model_kwargs(
        declared, TrainingSettings.model_validate(declared), "run"
    )


def test_the_migrated_arms_are_not_misplaced() -> None:
    for arm in (_CF, _LD):
        assert misplaced_model_kwargs(TrainingSettings.from_yaml(_ROOT / arm)) == {}


def test_the_flat_counterfactual_snapshot_lifts_to_the_base_node() -> None:
    want = _declared(_CF)
    legacy = json.loads(json.dumps(want))
    kw = legacy["model"]["model_kwargs"]
    node = kw.pop("base")
    kw["base_model_name"] = node["type"]
    kw["base_model_kwargs"] = node["params"]
    assert _lift(legacy)["model"]["model_kwargs"] == want["model"]["model_kwargs"]


@pytest.mark.parametrize("with_type", [True, False])
def test_the_flat_backbone_snapshot_lifts_to_the_node(with_type: bool) -> None:
    want = _declared(_LD)
    legacy = json.loads(json.dumps(want))
    node = legacy["model"]["model_kwargs"]["backbone"]
    flat = {**node["params"], **({"type": node["type"]} if with_type else {})}
    legacy["model"]["model_kwargs"]["backbone"] = flat
    assert _lift(legacy)["model"]["model_kwargs"] == want["model"]["model_kwargs"]


def test_the_flat_spellings_are_refused_in_authored_yaml() -> None:
    data = yaml.safe_load((_ROOT / _CF).read_text())
    kw = data["model"]["model_kwargs"]
    node = kw.pop("base")
    kw["base_model_name"], kw["base_model_kwargs"] = node["type"], node["params"]
    misplaced = misplaced_model_kwargs(TrainingSettings.settings_from_dict(data))
    assert set(misplaced) == {"base_model_name", "base_model_kwargs"}
    assert "moved into base.type" in misplaced["base_model_name"]
    data = yaml.safe_load((_ROOT / _LD).read_text())
    node = data["model"]["model_kwargs"]["backbone"]
    data["model"]["model_kwargs"]["backbone"] = {"type": node["type"], **node["params"]}
    assert "backbone" in misplaced_model_kwargs(TrainingSettings.settings_from_dict(data))
