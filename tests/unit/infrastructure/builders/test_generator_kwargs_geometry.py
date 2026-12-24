"""The data block's volume geometry reaches the constructor, on every path that builds through it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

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
