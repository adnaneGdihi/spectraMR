"""The one site resolver (SPEC-LIFECYCLE-001 D12): metadata.site, else the declared file-name rule."""

import logging
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.enums import GroupAxis
from spectramr.data.splits.site_resolver import (
    SITE_RESOLVER,
    SITE_SOURCE,
    SiteSplitError,
    record_site,
    require_sites,
    site_group_label,
    site_resolution_provenance,
)

PATTERN = r"(?P<site>hosp_[a-z])_sub\d+"


def test_metadata_site_wins_over_the_file_name() -> None:
    record = {"file_id": "hosp_b_sub01", "metadata": {"site": " Hosp_A "}}
    assert record_site(record, file_name_pattern=PATTERN) == "hosp_a"


def test_a_blank_metadata_site_falls_back_to_the_declared_rule_only() -> None:
    record = {"file_id": "hosp_b_sub01", "metadata": {"site": ""}}
    assert record_site(record) is None
    assert record_site(record, file_name_pattern=PATTERN) == "hosp_b"


def test_the_rule_full_matches_the_file_id_else_the_path_stem() -> None:
    assert (
        record_site({"primary_path": "/x/hosp_c_sub02.h5"}, file_name_pattern=PATTERN) == "hosp_c"
    )
    assert record_site({"file_id": "pre_hosp_c_sub02"}, file_name_pattern=PATTERN) is None


@pytest.mark.parametrize(
    "record",
    [
        {"file_id": "s1", "systemVendor": "SIEMENS"},
        {"file_id": "s1", "metadata": {"systemVendor": "SIEMENS"}},
        {"file_id": "s1", "metadata": {"institutionName": "HOSP_D"}},
    ],
)
def test_vendor_and_institution_are_not_sites(record) -> None:
    assert record_site(record, file_name_pattern=PATTERN) is None


def test_require_sites_raises_naming_the_record_and_the_unset_rule() -> None:
    records = [{"primary_path": "a.h5", "metadata": {"site": "x"}}, {"primary_path": "b.h5"}]
    with pytest.raises(SiteSplitError, match=r"(?s)'b\.h5'.*pattern is not set.*systemVendor"):
        require_sites(records, file_name_pattern=None, consumer="test")


def test_require_sites_names_a_file_the_rule_does_not_match() -> None:
    with pytest.raises(SiteSplitError, match=r"does not full-match 'odd'"):
        require_sites([{"file_id": "odd"}], file_name_pattern=PATTERN, consumer="test")


def test_site_group_label_takes_the_constant_case_folded_last() -> None:
    assert site_group_label({"primary_path": "a.h5"}, "Hosp_Z", None) == "hosp_z"
    with pytest.raises(ValueError, match="gives no 'site' either"):
        site_group_label({"primary_path": "a.h5"}, None, None)


def _cfg(holdout=None, axes=(), pattern=None):
    split = SimpleNamespace(
        holdout_site=holdout, train_sites=None, test_sites=None, site_file_name_pattern=pattern
    )
    return split, SimpleNamespace(required_axes=list(axes))


def test_provenance_is_none_without_a_site_consumer() -> None:
    assert site_resolution_provenance(*_cfg(), [{"file_id": "a"}]) is None


def test_provenance_counts_and_logs_the_file_name_records(caplog) -> None:
    records = [{"file_id": "hosp_a_sub01"}, {"file_id": "x", "metadata": {"site": "b"}}]
    with caplog.at_level(logging.INFO, logger="spectramr.data.splits.site_resolver"):
        stamp = site_resolution_provenance(*_cfg(axes=[GroupAxis.SITE], pattern=PATTERN), records)
    assert stamp == {
        "resolver": SITE_RESOLVER,
        "source": SITE_SOURCE,
        "file_name_pattern": PATTERN,
        "num_records": 2,
        "num_records_from_file_name": 1,
    }
    assert "hosp_a_sub01" in caplog.text



def test_provenance_ignores_train_sites_without_a_holdout() -> None:
    split = SimpleNamespace(
        holdout_site=None, train_sites=["a"], test_sites=None, site_file_name_pattern=None
    )
    assert site_resolution_provenance(split, SimpleNamespace(required_axes=[]), []) is None


def test_test_sites_alone_is_a_site_consumer() -> None:
    split = SimpleNamespace(
        holdout_site=None, train_sites=None, test_sites=["c"], site_file_name_pattern=None
    )
    stamp = site_resolution_provenance(split, SimpleNamespace(required_axes=[]), [])
    assert stamp is not None and stamp["num_records"] == 0
