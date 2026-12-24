"""``OneOfGroupSchema``: the closed member set and the weights of a named OneOf group."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.augmentation_groups import (
    AUGMENTATION_MEMBER_FLAGS,
    OneOfGroupSchema,
)


def test_a_group_of_known_weighted_members_loads() -> None:
    group = OneOfGroupSchema(members={"RandomNoise": 1, "RandomBlur": 2})
    assert set(group.members) <= set(AUGMENTATION_MEMBER_FLAGS)


@pytest.mark.parametrize(
    "members",
    [{"RandomNoise": 1, "Bogus": 1}, {"RandomNoise": 1}, {"RandomNoise": 1, "RandomBlur": -1}],
)
def test_an_unknown_member_a_single_member_or_a_bad_weight_raises(members) -> None:
    with pytest.raises(ValidationError):
        OneOfGroupSchema(members=members)
