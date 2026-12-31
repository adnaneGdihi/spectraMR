"""The data block's volume geometry reaches the constructor, on every path that builds through it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.solver_items import SolverItemsConfigSchema
from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
from spectramr.models.generators.classical_recon import ClassicalRecon


def _config(model_kwargs: dict, **block) -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(model_type="classical_recon", model_kwargs=model_kwargs),
        data=SimpleNamespace(quantitative=SimpleNamespace(**block)),
    )


def test_no_block_geometry_hands_none() -> None:
    config = _config({}, voxel_size_mm=None, field_direction=None)
    assert "field_geometry" not in resolve_generator_kwargs(config, model_cls=ClassicalRecon)


def test_planted_a_geometry_stated_in_model_kwargs_is_refused() -> None:
    config = _config({"field_geometry": {"b0_y": 1.0}}, voxel_size_mm=None, field_direction=None)
    with pytest.raises(ValueError, match="framework-owned"):
        resolve_generator_kwargs(config, model_cls=ClassicalRecon)


def _items_config(dataset_type: str, model_kwargs: dict) -> SimpleNamespace:
    config = _config(model_kwargs, voxel_size_mm=None, field_direction=None)
    config.data.dataset_type = dataset_type
    config.data.solver_items = SolverItemsConfigSchema(score=["md"])
    return config


def test_the_items_block_reaches_the_model_on_its_own_route_only() -> None:
    served = resolve_generator_kwargs(_items_config("solver_items", {}), model_cls=ClassicalRecon)
    assert served["solver_items"] == {"score": ["md"], "up_to": {}}
    other = resolve_generator_kwargs(_items_config("quantitative", {}), model_cls=ClassicalRecon)
    assert "solver_items" not in other


def test_planted_items_stated_in_model_kwargs_are_refused() -> None:
    config = _items_config("solver_items", {"solver_items": {"score": ["md"]}})
    with pytest.raises(ValueError, match="framework-owned"):
        resolve_generator_kwargs(config, model_cls=ClassicalRecon)
