"""``data.groups`` (SPEC-LIFECYCLE-001 D12): the default changes nothing, bad input raises at load."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.groups import DataGroupsConfigSchema, coerce_group_label
from spectramr.config.schemas.enums import GroupAxis
from spectramr.data.splits.group_labels import DEFAULT_REQUIRED_AXES


def test_the_default_requires_nothing_and_matches_the_loader_default() -> None:
    groups = DataConfigSchema().groups
    assert groups.required_axes == [] and groups.constants == {}
    assert tuple(groups.required_axes) == DEFAULT_REQUIRED_AXES


def test_axes_and_constants_parse_into_the_enum() -> None:
    groups = DataGroupsConfigSchema(
        required_axes=["vendor", "field", "pathology"],
        constants={"field": 0.064, "pathology": "none"},
    )
    assert groups.required_axes == [GroupAxis.VENDOR, GroupAxis.FIELD, GroupAxis.PATHOLOGY]
    assert groups.constants == {GroupAxis.FIELD: 0.064, GroupAxis.PATHOLOGY: "none"}


def test_the_block_is_frozen() -> None:
    with pytest.raises(ValidationError):
        DataGroupsConfigSchema().required_axes = [GroupAxis.SITE]  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"required_axes": ["scanner"]}, "required_axes"),
        ({"required_axes": ["site"], "constants": {"scanner": "x"}}, "constants"),
        ({"required_axes": ["site"], "sites": ["a"]}, "sites"),
        ({"required_axes": ["site", "site"]}, "repeats"),
        ({"required_axes": ["vendor"], "constants": {"site": "leiden"}}, "does not list"),
        ({"constants": {"vendor": "ge"}}, "does not list"),
        ({"required_axes": ["field"], "constants": {"field": "3T"}}, "tesla"),
        ({"required_axes": ["field"], "constants": {"field": True}}, "tesla"),
        ({"required_axes": ["field"], "constants": {"field": -1.5}}, "positive"),
        ({"required_axes": ["vendor"], "constants": {"vendor": ""}}, "non-empty"),
        ({"required_axes": ["vendor"], "constants": {"vendor": 3}}, "non-empty"),
    ],
)
def test_illegal_blocks_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        DataGroupsConfigSchema(**kwargs)


def test_coerce_accepts_numeric_strings_for_field_only() -> None:
    assert coerce_group_label(GroupAxis.FIELD, "1.5") == 1.5
    assert coerce_group_label(GroupAxis.SITE, "0066") == "0066"


# --- data.sampling.group_balanced (SPEC-LIFECYCLE-001 F7) -----------------------------------


def test_group_balanced_defaults_off() -> None:
    assert DataConfigSchema().sampling.group_balanced is False


def test_group_balanced_with_axes_parses() -> None:
    data = DataConfigSchema(
        groups={"required_axes": ["site"]}, sampling={"group_balanced": True}
    )
    assert data.sampling.group_balanced is True


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({}, "required_axes"),
        (
            {"groups": {"required_axes": ["site"]}, "meta_learning": {"enabled": True}},
            "meta_learning",
        ),
    ],
)
def test_group_balanced_without_its_backing_raises(extra: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        DataConfigSchema(sampling={"group_balanced": True}, **extra)


def test_a_misspelt_sampling_knob_raises() -> None:
    with pytest.raises(ValidationError, match="group_balance"):
        DataConfigSchema(sampling={"group_balance": True})
