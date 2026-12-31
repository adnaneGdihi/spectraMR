"""Load-time refusals of an HPO search space: planted violations, one per rule."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from spectramr.application.hpo.strategy_spaces import resolve_strategy_class, spec
from spectramr.application.hpo.validation import (
    HPOSearchSpaceError,
    classify_path,
    validate_sampled_config,
    validate_search_space,
)
from spectramr.config.settings import TrainingSettings

TEMPLATE = Path(__file__).parents[4] / "experiments/templates/comprehensive_config_template.yaml"


def _dists(space: dict) -> dict:
    return {path: spec(*t) for path, t in space.items()}


def _check(space: dict, **cfg_mut) -> None:
    cfg = yaml.safe_load(TEMPLATE.read_text())
    for dotted, value in cfg_mut.items():
        node = cfg
        *head, leaf = dotted.split("__")
        for k in head:
            node = node[k]
        node[leaf] = value
    settings = TrainingSettings.settings_from_dict(copy.deepcopy(cfg))
    validate_search_space(_dists(space), cfg, settings, resolve_strategy_class(settings))


def test_classify_path() -> None:
    assert classify_path("optimization.optimizer.learning_rate") == "field"
    assert classify_path("data.loader.batch_size") == "field"
    assert classify_path("data.batch_size") == "missing"  # retired spelling: refused, not renamed
    assert classify_path("losses.image_losses[name=kl].weight") == "field"
    assert classify_path("model.model_kwargs.dropout") == "open"
    assert classify_path("optimization.optimizer.no_such_field") == "missing"
    assert classify_path("learning_rate") == "missing"


def test_a_valid_space_passes() -> None:
    _check({"optimization.optimizer.learning_rate": ("loguniform", 1e-6, 1e-3)})


def test_path_missing_from_the_schema_raises() -> None:
    with pytest.raises(HPOSearchSpaceError, match=r"not in the 1\.0 schema"):
        _check({"learning_rate": ("loguniform", 1e-5, 1e-3)})


def test_a_retired_spelling_raises() -> None:
    with pytest.raises(HPOSearchSpaceError, match=r"data\.batch_size.*not in the 1\.0 schema"):
        _check({"data.batch_size": ("categorical", 2, 4)})


def test_path_the_strategy_family_does_not_read_raises() -> None:
    with pytest.raises(HPOSearchSpaceError, match="never read"):
        _check(
            {"losses.gan.lambda_adv": ("loguniform", 0.01, 10.0)},
            losses__gan={
                **yaml.safe_load(TEMPLATE.read_text())["losses"]["gan"],
                "enable_adversarial": True,
            },
        )


def test_path_whose_gate_is_off_raises() -> None:
    with pytest.raises(HPOSearchSpaceError, match=r"ema\.enabled is false"):
        _check({"ema.decay": ("uniform", 0.99, 0.9999)})


def test_open_ended_key_the_arm_does_not_declare_raises() -> None:
    with pytest.raises(HPOSearchSpaceError, match="does not declare it"):
        _check({"training.curriculum_ramp_rate": ("loguniform", 1e-3, 1e-2)})


def test_open_ended_key_the_arm_declares_passes() -> None:
    _check(
        {"model.model_kwargs.features": ("categorical", 16, 32)},
        model__model_kwargs__features=16,
    )


def test_bound_outside_the_validator_raises() -> None:
    with pytest.raises(HPOSearchSpaceError, match=r"cannot take 1\.5"):
        _check({"optimization.optimizer.beta2": ("uniform", 0.5, 1.5)})


# --- SPEC-LIFECYCLE-001 H1: the joint sample is revalidated in-process ---------------------


def test_an_invalid_joint_sample_is_a_search_space_error_so_the_trial_fails():
    cfg = yaml.safe_load(TEMPLATE.read_text())
    cfg["optimization"]["optimizer"]["learning_rate"] = -1.0
    with pytest.raises(HPOSearchSpaceError, match="learning_rate"):
        validate_sampled_config(cfg)


def test_a_valid_sample_passes():
    assert validate_sampled_config(yaml.safe_load(TEMPLATE.read_text())) is None
