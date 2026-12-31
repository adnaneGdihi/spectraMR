"""``undersampling.certification`` accepts measured levels and refuses anything malformed."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.acceleration import AccelerationConfigSchema

LEVEL = {"t": 1, "delta_hat": 0.9, "tau_hat": 2.4}


def _block(**level):
    return AccelerationConfigSchema(certification={"per_level": [{**LEVEL, **level}]})


def test_undeclared_is_none() -> None:
    assert AccelerationConfigSchema().certification is None


def test_a_level_loads_with_and_without_theta() -> None:
    assert _block().certification.per_level[0].theta_hat is None
    assert _block(theta_hat=0.31).certification.per_level[0].theta_hat == 0.31


@pytest.mark.parametrize(
    "bad",
    [
        {"t": -1},
        {"t": 1.5},
        {"delta_hat": -0.1},
        {"delta_hat": float("inf")},
        {"tau_hat": 0.0},
        {"tau_hat": float("nan")},
        {"theta_hat": float("nan")},
        {"theta_hat": -0.1},
        {"tau": 2.0},
    ],
    ids=str,
)
def test_a_malformed_level_is_refused(bad) -> None:
    with pytest.raises(ValidationError):
        _block(**bad)


@pytest.mark.parametrize("bad", [{}, {"per_level": []}, {"per_level": [LEVEL], "levels": 1}])
def test_a_malformed_block_is_refused(bad) -> None:
    with pytest.raises(ValidationError):
        AccelerationConfigSchema(certification=bad)
