"""The plane factory builds the owner's names and refuses others with the owner's message."""

from __future__ import annotations

import pytest

from spectramr.data.collation.strategies import CollateStrategyFactory
from spectramr.data.plane.collation import factory
from tests.unit.data.plane.collation._same import raised


def test_names_match_the_owner_and_unknown_raises():
    assert list(factory.STRATEGIES) == list(CollateStrategyFactory.STRATEGIES)
    for name in ("image", "slab", "sequence", "robust", "physics", "flow"):
        assert type(factory.create(name)) is factory.STRATEGIES[name]
    assert raised(factory.create, "universal") == raised(CollateStrategyFactory.create, "universal")
    with pytest.raises(ValueError):
        factory.create("image", padding_mode="mirror")
