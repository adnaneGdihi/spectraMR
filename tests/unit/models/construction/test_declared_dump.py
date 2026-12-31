"""The factory's dump keeps what the arm declared, so a declared density_power is not read as 1.6."""

from __future__ import annotations

import copy
import logging

import pytest

from spectramr.config.schemas.acceleration import AccelerationConfigSchema
from spectramr.models.construction.declared_dump import DeclaredDump, dump_declared
from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs


def _block(**declared):
    return AccelerationConfigSchema(
        acceleration_type="density_nested", schedule_type="power_law", **declared
    )


def _density(block) -> float:
    return resolve_undersampling_kwargs(block, {}, phase_encode_axis=None)["schedule_kwargs"][
        "density_power"
    ]


@pytest.mark.parametrize("value", [1.0, 1.6, 2.0, 3.0])
def test_a_declared_density_power_survives_the_dump(value) -> None:
    """Planted violation: a bare model_dump() resolved every declared value to 1.6."""
    block = _block(density_power=value)
    assert _density(block.model_dump()) == 1.6 or value == 1.6
    assert _density(dump_declared(block)) == value == _density(block)


def test_an_undeclared_density_power_keeps_the_literal_and_warns(caplog) -> None:
    caplog.set_level(logging.WARNING)
    assert _density(dump_declared(_block())) == 1.6
    assert "density_power is not declared" in caplog.text


def test_a_declared_value_does_not_warn(caplog) -> None:
    caplog.set_level(logging.WARNING)
    _density(dump_declared(_block(density_power=1.6)))
    assert "density_power is not declared" not in caplog.text


def test_the_dump_is_still_a_plain_equal_dict_and_survives_a_copy() -> None:
    block = _block(density_power=2.0)
    dumped = dump_declared(block)
    assert isinstance(dumped, dict) and dumped == block.model_dump()
    assert dumped.get("density_power") == 2.0
    clone = copy.deepcopy(dumped)
    assert isinstance(clone, DeclaredDump) and "density_power" in clone.model_fields_set


def test_non_models_pass_through() -> None:
    raw = {"a": 1}
    assert dump_declared(raw) is raw
    assert dump_declared(3) == 3
