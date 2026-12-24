"""A wrapper's flat ``denoising_model`` is refused in YAML and lifted to a node from a snapshot.

Planted per shape: the retired top-level field, a flat mapping in ``model_kwargs`` with the
``input_channels`` spelling, the ``model_type`` spelling, an inner channel count that differs from
the top-level one, both type spellings, a repeated channel, and both locations declared.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.model_kwarg_child_lift import (
    lift_denoising_field,
    reshape_flat,
)
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    misplaced_model_kwargs,
    refuse_misplaced_model_kwargs,
)
from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY
from spectramr.infrastructure.validation.resolved_config_rebuild import (
    settings_from_resolved_config,
)

_ROOT = Path(__file__).resolve().parents[4] / "experiments/inprogress"
# arm -> (legacy flat denoiser, where it sat)
_ARMS = {
    "diffusion/ambient_adps_m4raw_r8.yaml": (
        {"type": "enhanced_deep_unet", "features": [32, 64, 128, 256, 512], "time_dim": 128},
        "model",
    ),
    "diffusion/experiment_73_laplace_diffusion.yaml": (
        {"type": "diffusion_unet", "input_channels": 1, "output_channels": 1},
        "model_kwargs",
    ),
    "diffusion/experiment_96_sde_diffusion.yaml": (
        {
            "model_type": "standard_unet",
            "in_channels": 1,
            "out_channels": 1,
            "base_channels": 64,
            "dropout": 0.1,
        },
        "model",
    ),
    "promoted/exp_promoted_noise_adaptive_score.yaml": (
        {"type": "enhanced_deep_unet", "output_activation": None, "in_channels": 16},
        "model",
    ),
}


def _declared(arm: str) -> dict:
    settings = TrainingSettings.from_yaml(_ROOT / arm)
    return json.loads(json.dumps(settings.model_dump(mode="json", exclude_unset=True)))


def _legacy(arm: str) -> dict:
    flat, where = _ARMS[arm]
    legacy = _declared(arm)
    del legacy["model"]["model_kwargs"]["denoising_model"]
    if where == "model":
        legacy["model"]["denoising_model"] = dict(flat)
    else:
        legacy["model"]["model_kwargs"]["denoising_model"] = dict(flat)
    return legacy


def _snapshot(tmp_path: Path, declared: dict) -> TrainingSettings:
    path = tmp_path / "resolved_config.json"
    path.write_text(json.dumps({DECLARED_KEY: declared, "_ledger": {}}))
    return settings_from_resolved_config(path)


@pytest.mark.parametrize("arm", sorted(_ARMS))
def test_the_flat_snapshot_of_each_arm_lifts_to_its_node(arm: str, tmp_path: Path) -> None:
    rebuilt = _snapshot(tmp_path, _legacy(arm))
    assert rebuilt.model.model_kwargs == _declared(arm)["model"]["model_kwargs"]
    assert misplaced_model_kwargs(rebuilt) == {}


@pytest.mark.parametrize("arm", sorted(_ARMS))
def test_the_migrated_arm_is_not_misplaced(arm: str) -> None:
    assert misplaced_model_kwargs(TrainingSettings.from_yaml(_ROOT / arm)) == {}


def test_an_inner_channel_count_that_differs_from_the_top_level_one_is_kept(
    tmp_path: Path,
) -> None:
    node = _snapshot(tmp_path, _legacy("promoted/exp_promoted_noise_adaptive_score.yaml"))
    assert node.model.model_kwargs["denoising_model"]["params"] == {
        "output_activation": None,
        "in_channels": 16,
    }


def test_the_retired_top_level_field_is_refused_naming_its_new_home() -> None:
    data = yaml.safe_load((_ROOT / "diffusion/ambient_adps_m4raw_r8.yaml").read_text())
    data["model"]["denoising_model"] = {"type": "enhanced_deep_unet"}
    with pytest.raises(
        ValueError, match=r"model\.denoising_model.*model\.model_kwargs\.denoising_model"
    ):
        TrainingSettings.settings_from_dict(data)


def test_a_flat_mapping_in_model_kwargs_is_refused_in_authored_yaml() -> None:
    data = yaml.safe_load((_ROOT / "diffusion/experiment_73_laplace_diffusion.yaml").read_text())
    data["model"]["model_kwargs"]["denoising_model"] = {
        "type": "diffusion_unet",
        "input_channels": 1,
    }
    settings = TrainingSettings.settings_from_dict(data)
    with pytest.raises(ValueError, match="denoising_model"):
        refuse_misplaced_model_kwargs(settings)


def test_a_node_valued_denoising_model_is_not_a_legacy_key() -> None:
    from spectramr.infrastructure.builders.model_kwarg_relocation_table import relocation_for

    assert relocation_for("denoising_model", "score_based_diffusion", {"type": "u"}) is None
    assert relocation_for("denoising_model", "score_based_diffusion", {"type": "u", "x": 1})
    assert relocation_for("denoising_model", "score_based_diffusion", {"model_type": "u"})
    assert relocation_for("denoising_model", "consistency_model", {"type": "u", "x": 1}) is None


@pytest.mark.parametrize(
    ("flat", "match"),
    [
        ({"type": "a", "model_type": "b"}, "names two types"),
        ({"type": "a", "input_channels": 1, "in_channels": 2}, "spells 'in_channels' twice"),
    ],
)
def test_a_misshapen_flat_mapping_raises(flat: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        reshape_flat(flat, key="denoising_model", top={}, path="run")


def test_a_mapping_that_is_not_a_mapping_raises() -> None:
    with pytest.raises(ValueError, match="must be a mapping"):
        reshape_flat("unet", key="denoising_model", top={}, path="run")


def test_both_locations_declared_with_different_values_raise() -> None:
    declared = {
        "model": {
            "denoising_model": {"type": "a"},
            "model_kwargs": {"denoising_model": {"type": "b"}},
        }
    }
    with pytest.raises(ValueError, match="both declared"):
        lift_denoising_field(declared, "run")
    same = {
        "model": {
            "denoising_model": {"type": "a"},
            "model_kwargs": {"denoising_model": {"type": "a"}},
        }
    }
    assert "denoising_model" not in lift_denoising_field(same, "run")["model"]


def test_a_snapshot_without_the_field_is_returned_unchanged() -> None:
    declared = {"model": {"model_kwargs": {}}}
    assert lift_denoising_field(declared, "run") is declared
