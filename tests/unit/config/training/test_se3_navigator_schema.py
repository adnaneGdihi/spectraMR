"""Unit tests for the SE(3)-navigator training schema (B-3 of the VF campaign).

Direct-import per the source<->test pairing rule.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.se3_navigator import SE3NavigatorConfig


def test_defaults_valid() -> None:
    c = SE3NavigatorConfig()
    assert c.group == "SE3"
    assert c.lambda_se3_equivariance == 0.0


def test_frozen() -> None:
    c = SE3NavigatorConfig()
    with pytest.raises(ValidationError):
        c.group = "SO3"  # type: ignore[misc]


def test_extra_forbidden() -> None:
    with pytest.raises(ValidationError):
        SE3NavigatorConfig(unexpected_field=1)


def test_group_literal_enforced() -> None:
    with pytest.raises(ValidationError):
        SE3NavigatorConfig(group="SU2")


def test_equivariance_probe_knobs_validated() -> None:
    c = SE3NavigatorConfig(equivariance_num_rotations=3, equivariance_reduction="sum")
    assert (c.equivariance_num_rotations, c.equivariance_reduction) == (3, "sum")
    assert SE3NavigatorConfig().equivariance_num_rotations == 8
    with pytest.raises(ValidationError):
        SE3NavigatorConfig(equivariance_num_rotations=0)
    with pytest.raises(ValidationError):
        SE3NavigatorConfig(equivariance_reduction="max")
