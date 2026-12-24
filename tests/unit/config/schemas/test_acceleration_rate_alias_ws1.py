"""``undersampling.rate`` is retired: ``base_acceleration`` is the one spelling."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.acceleration import AccelerationConfigSchema


def test_rate_is_refused_and_names_base_acceleration() -> None:
    with pytest.raises(ValidationError, match=r"undersampling\.base_acceleration"):
        AccelerationConfigSchema(rate=8.0)
    assert "rate" not in AccelerationConfigSchema.model_fields


def test_default_base_acceleration() -> None:
    assert AccelerationConfigSchema().base_acceleration == 4.0
