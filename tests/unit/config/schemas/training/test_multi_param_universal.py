"""``training.multi_parameter.universal`` is off by default and refuses what it does not read."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.multi_param_universal import UniversalMappingSchema


def test_blocks_are_off_by_default_and_checked():
    empty = UniversalMappingSchema()
    assert empty.synthesis is None and empty.errors is None and empty.healthy is None
    for bad in (
        {"synthesise": {}},
        {"errors": {"weight": 0.0}},
        {"errors": {"contrasts": [0]}},
        {"synthesis": {"contrasts": []}},
        {"synthesis": {"contrasts": [1, 1]}},
    ):
        with pytest.raises(ValidationError):
            UniversalMappingSchema(**bad)
