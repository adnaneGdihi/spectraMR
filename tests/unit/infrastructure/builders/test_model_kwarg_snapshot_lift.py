"""The snapshot lift returns a snapshot with nothing misplaced unchanged."""

from __future__ import annotations

import json

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.model_kwarg_child_lift import lift_flat_backbone_type
from spectramr.infrastructure.builders.model_kwarg_snapshot_lift import (
    relocate_snapshot_model_kwargs,
)
from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY
from spectramr.infrastructure.validation.resolved_config_rebuild import (
    settings_from_resolved_config,
)
from tests.unit.infrastructure.builders.test_model_kwarg_relocations import _declared


def test_a_snapshot_without_misplaced_keys_is_returned_unchanged() -> None:
    declared = _declared({})
    settings = TrainingSettings.model_validate(declared)
    assert relocate_snapshot_model_kwargs(declared, settings, "run") is declared


def test_a_flat_forward_process_snapshot_is_lifted_into_the_process_node() -> None:
    node = {"type": "cartesian_mask", "params": {"forward_noise_sigma": 0.1}}
    legacy = _declared({"process": node})
    kwargs = legacy["model"]["model_kwargs"]
    kwargs.pop("process")
    kwargs.update(kspace_process_type="cartesian_mask", forward_noise_sigma=0.1)
    settings = TrainingSettings.model_validate(legacy)
    lifted = relocate_snapshot_model_kwargs(legacy, settings, "run")
    assert lifted["model"]["model_kwargs"]["process"] == node
    assert "forward_noise_sigma" not in lifted["model"]["model_kwargs"]
    assert "kspace_process_type" not in lifted["model"]["model_kwargs"]


_HAT_ARM = {"force_pure_kspace": False}


def _flat_declared(model_kwargs: dict) -> dict:
    """A snapshot written before the backbone node: ``_declared`` minus the fixture's node."""
    declared = _declared(model_kwargs)
    declared["model"]["model_kwargs"].pop("backbone")
    return declared


def test_a_flat_hat_snapshot_is_lifted_into_the_backbone_node() -> None:
    legacy = lift_flat_backbone_type(
        _flat_declared({**_HAT_ARM, "backbone_type": "hat", "depth": 6, "heads": 6, "window_size": 8}),
        "run",
    )
    settings = TrainingSettings.model_validate(legacy)
    lifted = relocate_snapshot_model_kwargs(legacy, settings, "run")["model"]["model_kwargs"]
    assert lifted["backbone"] == {
        "type": "hat",
        "params": {"num_layers": 6, "num_heads": 6, "window_size": 8},
    }
    assert not {"backbone_type", "depth", "heads", "window_size"} & set(lifted)


def test_a_flat_line_backbone_snapshot_drops_a_line_axis_its_acquisition_already_states() -> None:
    legacy = lift_flat_backbone_type(
        _flat_declared(
            {"force_pure_kspace": True, "backbone_type": "kspace_masked", "line_axis": -1, "depth": 4}
        ),
        "run",
    )
    legacy.setdefault("data", {})["acquisition"] = {"phase_encode_axis": -1, "acquired_pe_lines": 48}
    settings = TrainingSettings.model_validate(legacy)
    lifted = relocate_snapshot_model_kwargs(legacy, settings, "run")
    kwargs = lifted["model"]["model_kwargs"]
    assert kwargs["backbone"] == {"type": "kspace_masked", "params": {"num_layers": 4}}
    assert "line_axis" not in kwargs
    assert lifted["data"]["acquisition"]["phase_encode_axis"] == -1


def test_a_flat_complex_unet_snapshot_is_lifted_into_the_backbone_node() -> None:
    legacy = lift_flat_backbone_type(
        _flat_declared({"backbone_type": "complex_unet", "padding_mode": "reflect"}), "run"
    )
    settings = TrainingSettings.model_validate(legacy)
    lifted = relocate_snapshot_model_kwargs(legacy, settings, "run")["model"]["model_kwargs"]
    assert lifted["backbone"] == {"type": "complex_unet", "params": {"padding_mode": "reflect"}}
    assert not {"backbone_type", "padding_mode"} & set(lifted)


def _loaded(tmp_path, declared: dict) -> TrainingSettings:
    path = tmp_path / "resolved_config.json"
    path.write_text(json.dumps({DECLARED_KEY: declared}))
    return settings_from_resolved_config(path)


def test_a_flat_dit_snapshot_loads_into_the_node_with_its_family_knobs(tmp_path) -> None:
    legacy = _flat_declared({"backbone_type": "dit", "depth": 6, "heads": 4})
    kwargs = _loaded(tmp_path, legacy).model.model_kwargs
    assert kwargs["backbone"] == {"type": "dit", "params": {"num_layers": 6, "num_heads": 4}}
    assert not {"backbone_type", "depth", "heads"} & set(kwargs)


def test_a_flat_snapshot_type_beside_a_node_of_another_type_raises(tmp_path) -> None:
    legacy = _declared({"backbone_type": "dit", "backbone": {"type": "hat", "params": {}}})
    with pytest.raises(ValueError, match="cannot say which one the run used"):
        _loaded(tmp_path, legacy)


def test_a_snapshot_without_a_flat_backbone_type_is_not_touched() -> None:
    declared = _declared({})
    assert lift_flat_backbone_type(declared, "run") is declared
