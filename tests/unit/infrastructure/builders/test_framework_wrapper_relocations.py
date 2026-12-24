"""The framework wrappers' flat child spellings are refused in YAML and lifted from a snapshot.

Planted: the ``base_model_type`` scalar, the ``base_model_kwargs`` dict spread, the ``*``
remainder of the uncertainty wrapper (and its wrapper-owned keys staying put), and the PGGS
``pags_model`` / ``lpd_model`` mappings reshaped whole.
"""

from __future__ import annotations

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.model_kwarg_relocations import misplaced_model_kwargs
from spectramr.infrastructure.builders.model_kwarg_snapshot_lift import (
    relocate_snapshot_model_kwargs,
)
from tests.unit.infrastructure.builders.test_model_kwarg_relocations import _authored


def _settings(model_type: str, model_kwargs: dict) -> TrainingSettings:
    data = _authored({}, model_type=model_type)
    data["model"]["model_kwargs"] = model_kwargs
    return TrainingSettings.settings_from_dict(data)


def _lift(model_type: str, model_kwargs: dict) -> dict:
    declared = _settings(model_type, model_kwargs).model_dump(mode="json", exclude_unset=True)
    return relocate_snapshot_model_kwargs(
        declared, TrainingSettings.model_validate(declared), "run"
    )["model"]["model_kwargs"]


@pytest.mark.parametrize("model_type", ["symbolic_regression_wrapper", "reflexion_reconstruction"])
def test_a_base_wrapper_snapshot_lifts_the_type_and_spreads_the_kwargs(model_type: str) -> None:
    flat = {"base_model_type": "standard_unet", "base_model_kwargs": {"features": 8}}
    assert _lift(model_type, flat) == {"base": {"type": "standard_unet", "params": {"features": 8}}}


def test_a_base_wrapper_without_a_type_takes_the_default_nodes() -> None:
    lifted = _lift("reflexion_reconstruction", {"base_model_kwargs": {"features": 8}})
    assert lifted == {"base": {"type": "standard_unet", "params": {"features": 8}}}


def test_the_uncertainty_remainder_moves_and_the_wrappers_own_keys_stay() -> None:
    flat = {"base_model_type": "standard_unet", "features": 8, "mc_dropout_p": 0.2, "num_ensemble": 3}
    assert _lift("uncertainty_wrapper", flat) == {
        "base": {"type": "standard_unet", "params": {"features": 8}},
        "mc_dropout_p": 0.2,
        "num_ensemble": 3,
    }


def test_the_pggs_mappings_are_reshaped_whole() -> None:
    flat = {
        "pags_model": {"model_type": "medgs", "n_gaussians": 4},
        "lpd_model": {"type": "latent_gaussian_diffusion"},
    }
    assert _lift("pggs_pipeline", flat) == {
        "pags": {"type": "medgs", "params": {"n_gaussians": 4}},
        "lpd": {"type": "latent_gaussian_diffusion"},
    }


@pytest.mark.parametrize(
    ("model_type", "flat", "keys"),
    [
        ("reflexion_reconstruction", {"base_model_type": "standard_unet"}, {"base_model_type"}),
        (
            "symbolic_regression_wrapper",
            {"base_model_kwargs": {"features": 8}},
            {"base_model_kwargs"},
        ),
        ("uncertainty_wrapper", {"features": 8, "mc_dropout_p": 0.1}, {"features"}),
        ("pggs_pipeline", {"pags_model": {"type": "medgs"}}, {"pags_model"}),
    ],
)
def test_the_flat_spelling_is_refused_in_authored_yaml(
    model_type: str, flat: dict, keys: set[str]
) -> None:
    assert set(misplaced_model_kwargs(_settings(model_type, flat))) == keys


def test_the_remainder_record_does_not_leak_to_another_wrapper() -> None:
    settings = _settings("reflexion_reconstruction", {"features": 8})
    assert "base.params" not in misplaced_model_kwargs(settings).get("features", "")


def _snapshot(tmp_path, model: dict):
    import json

    from spectramr.infrastructure.validation.resolved_config_artifact import DECLARED_KEY
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )

    declared = _settings("adversarial_purification", {}).model_dump(mode="json", exclude_unset=True)
    declared["model"].update(model)
    path = tmp_path / "resolved_config.json"
    path.write_text(json.dumps({DECLARED_KEY: declared, "_ledger": {}}))
    return settings_from_resolved_config(path)


def test_a_base_diffusion_config_snapshot_round_trips_to_the_base_node(tmp_path) -> None:
    legacy = {
        "base_diffusion_config": {
            "base_model_type": "score_based_diffusion",
            "base_model_kwargs": {"inner_in_channels": 2, "timesteps": 10},
        }
    }
    rebuilt = _snapshot(tmp_path, legacy)
    assert rebuilt.model.model_kwargs["base"] == {
        "type": "score_based_diffusion",
        "params": {"in_channels": 2, "timesteps": 10},
    }
    assert not hasattr(rebuilt.model, "base_diffusion_config")


def test_a_base_diffusion_config_without_a_type_takes_the_handlers_default(tmp_path) -> None:
    rebuilt = _snapshot(tmp_path, {"base_diffusion_config": {}})
    assert rebuilt.model.model_kwargs["base"] == {"type": "conditional_diffusion_generator"}


def test_base_diffusion_config_and_a_different_base_raise(tmp_path) -> None:
    model = {
        "base_diffusion_config": {"base_model_type": "a"},
        "model_kwargs": {"base": {"type": "b"}},
    }
    with pytest.raises(ValueError, match="both declared"):
        _snapshot(tmp_path, model)


def test_the_retired_field_is_refused_in_authored_yaml() -> None:
    data = _authored({}, model_type="adversarial_purification")
    data["model"]["base_diffusion_config"] = {"base_model_type": "a"}
    with pytest.raises(
        ValueError, match=r"model\.base_diffusion_config.*model\.model_kwargs\.base"
    ):
        TrainingSettings.settings_from_dict(data)


def test_a_pags_model_with_a_nested_model_kwargs_lifts_it_into_params_for_the_judge() -> None:
    """The nested form is not flattened by the lift; the node judge then refuses the key."""
    flat = {"pags_model": {"type": "medgs", "model_kwargs": {"n_gaussians": 4}}}
    lifted = _lift("pggs_pipeline", flat)
    assert lifted == {"pags": {"type": "medgs", "params": {"model_kwargs": {"n_gaussians": 4}}}}
