"""The wrapper models' flat ``backbone`` spelling is refused in YAML and lifted from a snapshot.

Planted per shape: a scalar ``backbone`` key, a flat remainder with and without ``backbone``,
a ``backbone_kwargs`` dict spread, and each guard (a node-valued key, a key the constructor
names, another model_type, a conflict, a non-mapping spread, key order).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.model_kwarg_relocation_table import (
    Relocation,
    relocation_for,
    validate_relocation_scopes,
)
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    misplaced_model_kwargs,
    refuse_misplaced_model_kwargs,
)
from spectramr.infrastructure.builders.model_kwarg_snapshot_lift import (
    relocate_snapshot_model_kwargs,
)

_ROOT = Path(__file__).resolve().parents[4] / "experiments/inprogress"
_ARMS = {
    "loupe": ("learnable_acquisition/exp_loupe_8x_brain.yaml", {"backbone": "unet"}),
    "pilot": (
        "learnable_acquisition/exp_pilot_8x_brain.yaml",
        {"backbone": "unet", "num_shots": 50, "samples_per_shot": 256},
    ),
    "bald": (
        "active_acquisition/exp_bald_8x_brain.yaml",
        {
            "backbone": "unet",
            "mc_dropout_p": 0.1,
            "num_posterior_samples": 16,
        },
    ),
    "edm": (
        "diffusion/exp_edm_baseline.yaml",
        {
            "base_channels": 128,
            "time_dim": 256,
            "timesteps": 1000,
        },
    ),
    "pnp": (
        "self_supervised/cs_pnp_unet_sense_m4raw_r4.yaml",
        {"num_iterations": 5, "backbone": "standard_unet", "backbone_kwargs": {"features": 64}},
    ),
}


def _legacy(arm: str) -> tuple[dict, dict]:
    """``(the arm's _declared block, the same run in the pre-node flat spelling)``."""
    path, flat = _ARMS[arm]
    declared = TrainingSettings.from_yaml(_ROOT / path).model_dump(mode="json", exclude_unset=True)
    legacy = json.loads(json.dumps(declared))
    legacy["model"]["model_kwargs"] = dict(flat)
    return declared, legacy


def _authored(arm: str) -> TrainingSettings:
    """The arm as an author would load it, with the pre-node flat ``model_kwargs``."""
    path, flat = _ARMS[arm]
    data = yaml.safe_load((_ROOT / path).read_text())
    data["model"]["model_kwargs"] = dict(flat)
    return TrainingSettings.settings_from_dict(data)


def _lift(declared: dict) -> dict:
    settings = TrainingSettings.model_validate(declared)
    return relocate_snapshot_model_kwargs(declared, settings, "run")


@pytest.mark.parametrize("arm", sorted(_ARMS))
def test_the_flat_snapshot_of_each_arm_lifts_to_its_node(arm: str) -> None:
    declared, legacy = _legacy(arm)
    # `timesteps` is an SSOT copy of training.diffusion.timesteps: the lift drops it when equal.
    assert _lift(legacy)["model"]["model_kwargs"] == declared["model"]["model_kwargs"]


@pytest.mark.parametrize("arm", sorted(_ARMS))
def test_the_migrated_arm_is_not_misplaced(arm: str) -> None:
    path, _ = _ARMS[arm]
    assert misplaced_model_kwargs(TrainingSettings.from_yaml(_ROOT / path)) == {}


def test_a_flat_key_the_backbone_does_not_declare_lifts_and_is_refused_in_the_node() -> None:
    """The old build raised on it; the lift moves it, and the node judge refuses it there."""
    _, legacy = _legacy("bald")
    legacy["model"]["model_kwargs"]["base_channels"] = 64
    lifted = _lift(legacy)
    assert lifted["model"]["model_kwargs"]["backbone"]["params"] == {"base_channels": 64}
    misplaced = misplaced_model_kwargs(TrainingSettings.model_validate(lifted))
    assert set(misplaced) == {"backbone.params.base_channels"}
    assert "declares no parameter" in misplaced["backbone.params.base_channels"]


@pytest.mark.parametrize("arm", ["loupe", "bald", "pnp"])
def test_the_flat_spelling_is_refused_in_authored_yaml(arm: str) -> None:
    settings = _authored(arm)
    with pytest.raises(ValueError, match=r"backbone"):
        refuse_misplaced_model_kwargs(settings)


def test_a_flat_remainder_key_is_refused_naming_its_param_path() -> None:
    misplaced = misplaced_model_kwargs(_authored("edm"))
    assert "moved into backbone.params.base_channels" in misplaced["base_channels"]


def test_a_key_sorted_before_backbone_does_not_break_the_lift() -> None:
    """``activation`` < ``backbone``: the scalar slot value must be lifted first."""
    _, legacy = _legacy("bald")
    legacy["model"]["model_kwargs"]["activation"] = "silu"
    lifted = _lift(legacy)["model"]["model_kwargs"]["backbone"]
    assert lifted["type"] == "unet"
    assert lifted["params"]["activation"] == "silu"


def test_a_key_the_constructor_names_stays_on_the_parent() -> None:
    _, legacy = _legacy("bald")
    legacy["model"]["model_kwargs"]["base_channels"] = 64
    kwargs = _lift(legacy)["model"]["model_kwargs"]
    assert kwargs["mc_dropout_p"] == 0.1 and kwargs["num_posterior_samples"] == 16
    assert kwargs["backbone"]["params"] == {"base_channels": 64}


def test_a_node_valued_backbone_is_not_a_legacy_key() -> None:
    assert relocation_for("backbone", "loupe", {"type": "unet"}) is None
    assert relocation_for("backbone", "loupe", "unet") is not None


def test_the_remainder_record_binds_only_the_wrapper_models() -> None:
    assert relocation_for("*", "loupe") is not None
    assert relocation_for("*", "cs_pnp_unet_sense") is None
    assert relocation_for("*", "kspace_cold_diffusion") is None


def test_a_flat_key_and_a_node_param_that_disagree_raise() -> None:
    _, legacy = _legacy("bald")
    legacy["model"]["model_kwargs"]["backbone"] = "unet"
    legacy["model"]["model_kwargs"]["base_channels"] = 32
    declared = json.loads(json.dumps(legacy))
    declared["model"]["model_kwargs"]["backbone"] = {
        "type": "unet",
        "params": {"base_channels": 64},
    }
    # a node and a flat key are both declared: the lift cannot say which one the run used
    with pytest.raises(
        ValueError, match=r"backbone\.params\.base_channels=64; the snapshot cannot"
    ):
        _lift(declared)


def test_a_backbone_kwargs_that_is_not_a_mapping_raises() -> None:
    _, legacy = _legacy("pnp")
    legacy["model"]["model_kwargs"]["backbone_kwargs"] = [1]
    with pytest.raises(ValueError, match="must be a mapping"):
        _lift(legacy)


def test_a_backbone_kwargs_key_the_node_declares_differently_raises() -> None:
    _, legacy = _legacy("pnp")
    legacy["model"]["model_kwargs"]["backbone"] = {
        "type": "standard_unet",
        "params": {"features": 8},
    }
    with pytest.raises(ValueError, match=r"backbone\.params\.features=8; the snapshot cannot"):
        _lift(legacy)


def test_the_target_grammar_admits_the_spread_and_the_key_template_only() -> None:
    def rec(target: str) -> dict:
        return {"x": (Relocation((target,), "child", "d", "r", ("loupe",)),)}

    for good in (
        "backbone.params.*",
        "backbone.params.{key}",
        "backbone.type",
        "backbone.params.w",
        "backbone",
    ):
        validate_relocation_scopes(rec(good), {"loupe"})
    for bad in ("backbone.params.**", "backbone.params.", "backbone.params.{k}", "a.b.c"):
        with pytest.raises(ValueError, match="not a valid target"):
            validate_relocation_scopes(rec(bad), {"loupe"})


def test_a_node_defect_in_an_alias_snapshot_raises_with_its_own_message() -> None:
    """A dotted finding is not a legacy key: the ``*`` record must not claim it."""
    _, legacy = _legacy("loupe")
    legacy["model"]["model_kwargs"]["backbone"] = {"type": "unet", "params": {"nope": 1}}
    with pytest.raises(ValueError, match="declares no parameter 'nope'") as err:
        _lift(legacy)
    assert "No relocation is recorded" not in str(err.value)
