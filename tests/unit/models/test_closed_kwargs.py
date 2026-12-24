"""Planted: a closed ``**kwargs`` class refuses an undeclared key (authored) and drops it (snapshot)."""

from __future__ import annotations

import logging

import pytest
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    KwargClass,
    judge_model_kwargs,
    refuse_misplaced_model_kwargs,
)
from spectramr.infrastructure.builders.model_kwarg_snapshot_lift import (
    relocate_snapshot_model_kwargs,
)
from spectramr.models.closed_kwargs import closed_kwargs_params
from spectramr.models.constructor_schema import Declaration, model_constructor_schema, read_schema
from spectramr.models.init_registry import populate_model_registry
from tests.utils.minimal_settings import _FIXTURE_DIR

CLOSED = {
    "latent_gaussian_diffusion": "attention_levels",
    "latent_diffusion": "num_res_blocks",
    "hybrid_qmap_generator": "in_channels",
    "image_cold_diffusion": "timesteps",
    "vit_kan_generator": "depth",
}
BOGUS = "planted_dead_knob"


def _authored(model_type: str, model_kwargs: dict) -> dict:
    base = yaml.safe_load((_FIXTURE_DIR / "reconstruction.yaml").read_text())
    base["model"] = {"model_type": model_type, "model_kwargs": model_kwargs}
    return base


def _settings(model_type: str, model_kwargs: dict) -> TrainingSettings:
    return TrainingSettings.settings_from_dict(_authored(model_type, model_kwargs))


@pytest.fixture(scope="module", autouse=True)
def _registry() -> None:
    populate_model_registry()


@pytest.mark.parametrize("model_type", sorted(CLOSED))
def test_the_class_is_closed_and_reads_its_own_keys(model_type: str) -> None:
    schema = model_constructor_schema(model_type)
    assert schema.closed
    assert read_schema(schema, BOGUS) is Declaration.UNDECLARED
    assert read_schema(schema, CLOSED[model_type]) is not Declaration.UNDECLARED


@pytest.mark.parametrize("model_type", sorted(CLOSED))
def test_an_undeclared_key_is_refused_when_authored(model_type: str) -> None:
    settings = _settings(model_type, {BOGUS: 1})
    assert judge_model_kwargs(settings)[BOGUS].kind is KwargClass.STRIPPED
    with pytest.raises(ValueError, match=BOGUS):
        refuse_misplaced_model_kwargs(settings)


@pytest.mark.parametrize("model_type", sorted(CLOSED))
def test_an_undeclared_key_is_dropped_from_a_snapshot_with_a_warning(model_type, caplog) -> None:
    declared = _settings(model_type, {BOGUS: 1}).model_dump(mode="json", exclude_unset=True)
    settings = TrainingSettings.model_validate(declared)
    with caplog.at_level(logging.WARNING):
        lifted = relocate_snapshot_model_kwargs(declared, settings, "run")
    assert BOGUS not in (lifted["model"].get("model_kwargs") or {})
    assert any(BOGUS in r.getMessage() for r in caplog.records)


def test_a_declared_key_is_accepted_and_the_helper_is_extra_forbid() -> None:
    settings = _settings(
        "latent_gaussian_diffusion", {"attention_levels": [1], "num_res_blocks": 3}
    )
    assert not any(j.misplaced for j in judge_model_kwargs(settings).values())
    params = closed_kwargs_params("P", ("a",))
    assert set(params.model_fields) == {"a"}
    with pytest.raises(ValueError):
        params(b=1)
