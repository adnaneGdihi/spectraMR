"""``data.split.site_file_name_pattern``: validated, read only beside a site consumer (D12)."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.split_domain import (
    DataSplitConfigSchema,
    compile_site_file_name_pattern,
)

PATTERN = r"(?P<site>hosp_[a-z])_sub\d+"


def test_the_default_is_no_file_name_rule() -> None:
    assert DataSplitConfigSchema().site_file_name_pattern is None


@pytest.mark.parametrize(
    ("pattern", "match"), [("(?P<site>", "is not a regex"), (r"(\w+)_sub", "no named group 'site'")]
)
def test_a_pattern_that_cannot_name_a_site_raises(pattern, match) -> None:
    with pytest.raises(ValueError, match=match):
        compile_site_file_name_pattern(pattern)
    with pytest.raises(ValidationError, match=match):
        DataSplitConfigSchema(site_file_name_pattern=pattern)


@pytest.mark.parametrize(
    "data",
    [
        {"split": {"holdout_site": "hosp_a", "site_file_name_pattern": PATTERN}},
        {"split": {"site_file_name_pattern": PATTERN}, "groups": {"required_axes": ["site"]}},
    ],
)
def test_a_pattern_beside_a_site_consumer_is_accepted(data) -> None:
    assert DataConfigSchema(**data).split.site_file_name_pattern == PATTERN


@pytest.mark.parametrize(
    "split",
    [
        {"site_file_name_pattern": PATTERN},
        # train_sites is read only beside holdout_site, so it alone reads no site.
        {"site_file_name_pattern": PATTERN, "train_sites": ["hosp_a"]},
    ],
)
def test_a_pattern_with_no_site_consumer_is_refused_as_inert(split) -> None:
    with pytest.raises(ValidationError, match="would be inert"):
        DataConfigSchema(split=split)


def test_test_sites_is_a_site_consumer_for_the_pattern() -> None:
    split = {"test_sites": ["hosp_c"], "site_file_name_pattern": PATTERN}
    assert DataConfigSchema(split=split).split.test_sites == ["hosp_c"]


def test_train_sites_without_a_holdout_site_is_refused_as_inert() -> None:
    with pytest.raises(ValidationError, match="train_sites is read only beside"):
        DataConfigSchema(split={"train_sites": ["hosp_a"]})
    split = {"holdout_site": "hosp_b", "train_sites": ["hosp_a"]}
    assert DataConfigSchema(split=split).split.train_sites == ["hosp_a"]


@pytest.mark.parametrize(
    "split", [{"test_sites": ["hosp_c"]}, {"few_shot": {"num_subjects": 1, "seed": 0}}]
)
def test_site_split_knobs_are_refused_under_multi_domain(split) -> None:
    domains = [{"name": "src", "index_path": "a.json"}, {"name": "tgt", "index_path": "b.json"}]
    with pytest.raises(ValidationError, match=r"not applied under data\.multi_domain"):
        DataConfigSchema(split=split, multi_domain={"enabled": True, "domains": domains})
