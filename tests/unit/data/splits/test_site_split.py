"""The one site resolver and the LOSO partition (D12); H5 test sites dropped and stamped."""

import pytest

from spectramr.config.schemas.data.split_domain import DataSplitConfigSchema
from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.index.manifest_v1 import WHOLE, load_v1, records_from_columns
from spectramr.data.splits.site_resolver import record_site
from spectramr.data.splits.site_split import (
    SITE_RESOLVER,
    SiteSplitError,
    SplitSitesStamp,
    split_sites_stamp,
    validate_test_sites,
)
from spectramr.data.splits.site_split_apply import partition_pre_split
from tests.unit.data._site_records import (
    ROWS,
    manifest_loader_split,
    pool_split,
    site_cfg,
    write_manifest,
)


def _rec(path: str, site: str | None, subject: str) -> dict:
    meta = {"site": site} if site is not None else {}
    return {"primary_path": path, "subject_id": subject, "metadata": meta}


TRAIN = [
    _rec("t0.h5", "hosp_a", "s0"),
    _rec("t1.h5", "TEST_X", "s1"),
    _rec("t2.h5", "site_10", "s2"),
]
VAL = [_rec("v0.h5", "hosp_b", "s3"), _rec("v1.h5", "test_x", "s4")]

# --- declarations (green) ---------------------------------------------------------------


def test_site_split_error_is_a_value_error() -> None:
    assert issubclass(SiteSplitError, ValueError)


def test_split_sites_stamp_keys_are_all_required() -> None:
    expected = {"train", "val", "test", "declared_test_sites", "holdout_site", "resolver"}
    assert SplitSitesStamp.__required_keys__ == expected
    assert SplitSitesStamp.__optional_keys__ == frozenset()


def test_resolver_name_is_versioned() -> None:
    assert SITE_RESOLVER.endswith("/v1")


# Rewritten on purpose: the knob is mounted now that site_split_apply reads it (rule 8).
def test_test_sites_is_mounted_on_the_schema() -> None:
    assert DataSplitConfigSchema(test_sites=["Hosp_C"]).test_sites == ["Hosp_C"]
    assert DataSplitConfigSchema().test_sites is None


# --- the one resolver ---------------------------------------------------------------------


def test_record_site_reads_metadata_site_case_folded() -> None:
    assert record_site({"metadata": {"site": "Hosp_A"}}) == "hosp_a"


def test_record_site_never_falls_back_to_the_vendor() -> None:
    assert record_site({"file_id": "sub02", "metadata": {"systemVendor": "SIEMENS"}}) is None


def test_a_v1_record_without_a_site_column_has_no_site(tmp_path) -> None:
    """Manifest v1 has no vendor column; a record's site is its ``site`` column or nothing."""
    (parsed,) = records_from_columns({"path": ["a.h5"], "site": [None]}, tmp_path)
    assert record_site(parsed) is None


# The user's decision (a vendor is not a site) leaves record (b) with no site, so "both routes
# agree" is pinned twice: the same refusal on (b), the same split once (d) is named by the
# declared file-name rule.
@pytest.mark.parametrize("holdout", ["hosp_a", ["hosp_a", "hosp_c"]])
def test_both_load_routes_refuse_a_siteless_record_identically(holdout, tmp_path) -> None:
    manifest = write_manifest(tmp_path)
    with pytest.raises(SiteSplitError) as ml:
        manifest_loader_split(holdout, manifest)
    with pytest.raises(SiteSplitError) as ib:
        pool_split(holdout, manifest)
    assert str(ml.value) == str(ib.value)
    assert "sub02.h5'" in str(ml.value)


@pytest.mark.parametrize("holdout", ["hosp_a", ["hosp_a", "hosp_c"]])
def test_both_load_routes_resolve_a_record_site_identically(holdout, tmp_path) -> None:
    """The election: the self-indexed and the manifest pool routes both partition on record_site."""
    pattern = r"(?P<site>.+)_sub\d+"
    rows = [r for r in ROWS if r["path"] not in ("sub02.h5", "sub06.h5")]
    manifest = write_manifest(tmp_path, rows)
    records = load_v1(manifest, knob="test", strategy=WHOLE, seed=0, naming="release").records
    held = {holdout} if isinstance(holdout, str) else set(holdout)
    expected = {
        r["relative_path"] for r in records if record_site(r, file_name_pattern=pattern) in held
    }
    assert "hosp_a_sub04.h5" in expected  # named by its file name only
    _, ml_val = manifest_loader_split(holdout, manifest, pattern)
    _, ib_val = pool_split(holdout, manifest, pattern)
    assert ml_val == expected
    assert ib_val == expected


# --- the site leave-one-out (spectramr_io, through ManifestLoader.load_index) ------------------


def _partition(tmp_path, records, holdout=None, train_sites=None, pattern=None):
    rows = [
        {"path": r["primary_path"], "subject_id": r["subject_id"], **r["metadata"]}
        for r in records
    ]
    data = site_cfg(holdout, pattern, write_manifest(tmp_path, rows))
    data.split = data.split.model_copy(update={"type": "loso", "train_sites": train_sites})
    out = ManifestLoader.load_index(data, 0)
    return out.train, out.val


def _names(records):
    return [r["relative_path"] for r in records]


def test_partition_keeps_order_and_matches_exactly(tmp_path) -> None:
    train, val = _partition(tmp_path, TRAIN + VAL, holdout="Test_X")
    assert _names(val) == ["t1.h5", "v1.h5"]
    assert _names(train) == ["t0.h5", "t2.h5", "v0.h5"]


def test_partition_raises_on_a_holdout_matching_no_record(tmp_path) -> None:
    with pytest.raises(ValueError, match=r'held_out \["site_1"\] match no record'):
        _partition(tmp_path, TRAIN, holdout="site_1")


def test_partition_raises_naming_a_train_sites_entry_matching_no_record(tmp_path) -> None:
    with pytest.raises(ValueError, match=r'train_values \["nowhere"\] match no record'):
        _partition(tmp_path, TRAIN + VAL, holdout="Test_X", train_sites=["hosp_a", "Nowhere"])


def test_partition_raises_naming_a_record_with_no_site(tmp_path) -> None:
    with pytest.raises(SiteSplitError, match=r"(?s)x\.h5'.*systemVendor is not a site"):
        _partition(tmp_path, [*TRAIN, _rec("x.h5", None, "s9")], holdout="hosp_a")


# --- test sites held out of decided sides ------------------------------------------------


def _drop(train, val, sites):
    split = DataSplitConfigSchema(test_sites=sorted(sites) or None)
    from spectramr.data.splits.site_split_apply import SiteSplitSink

    sink = SiteSplitSink()
    train, val = partition_pre_split(split, train, val, sink, seed=0)
    return train, val, sink.test_records


def test_no_test_site_survives_in_train_or_val() -> None:
    train, val, dropped = _drop(list(TRAIN), list(VAL), {"test_x"})
    assert {record_site(r) for r in train + val}.isdisjoint({"test_x"})
    assert {r["primary_path"] for r in dropped} == {"t1.h5", "v1.h5"}
    assert [r["primary_path"] for r in train] == ["t0.h5", "t2.h5"]
    assert [r["primary_path"] for r in val] == ["v0.h5"]


def test_a_test_site_does_not_select_a_site_it_is_a_substring_of() -> None:
    train, _, dropped = _drop(
        [_rec("a.h5", "site_1", "s0"), _rec("b.h5", "site_10", "s1")], [], {"site_1"}
    )
    assert [r["primary_path"] for r in dropped] == ["a.h5"]
    assert [r["primary_path"] for r in train] == ["b.h5"]


def test_a_record_with_no_site_raises() -> None:
    with pytest.raises(SiteSplitError, match="no site"):
        _drop([_rec("a.h5", None, "s0")], [], {"hosp_a"})


def test_a_declared_site_matching_no_record_raises() -> None:
    with pytest.raises(ValueError, match="nowhere"):
        _drop(list(TRAIN), list(VAL), {"nowhere"})


def test_no_test_sites_returns_the_splits_unchanged() -> None:
    train, val, dropped = _drop(list(TRAIN), list(VAL), set())
    assert (train, val, dropped) == (TRAIN, VAL, [])


# --- validate_test_sites ----------------------------------------------------------------


def _validate(test_sites, *, holdout=None, train_sites=None, dataset_type="kspace", paired=False):
    return validate_test_sites(
        test_sites,
        holdout_site=holdout,
        train_sites=train_sites,
        dataset_type=dataset_type,
        paired_route=paired,
    )


def test_a_test_site_equal_to_holdout_site_raises() -> None:
    with pytest.raises(SiteSplitError, match="holdout_site"):
        _validate(["Hosp_B"], holdout="hosp_b")


def test_a_list_holdout_site_is_compared_entry_by_entry() -> None:
    with pytest.raises(SiteSplitError, match="holdout_site"):
        _validate(["hosp_c"], holdout=["hosp_b", "hosp_c"])
    assert _validate(["hosp_d"], holdout=["hosp_b", "hosp_c"]) == frozenset({"hosp_d"})


def test_a_test_site_in_train_sites_raises() -> None:
    with pytest.raises(SiteSplitError, match="train_sites"):
        _validate(["hosp_a"], train_sites=["hosp_a", "hosp_b"])


def test_test_sites_on_a_self_indexed_type_raises() -> None:
    with pytest.raises(SiteSplitError, match="npy_slice"):
        _validate(["hosp_a"], dataset_type="npy_slice")


def test_test_sites_on_the_paired_route_raises() -> None:
    with pytest.raises(SiteSplitError, match="paired"):
        _validate(["hosp_a"], dataset_type="nifti_paired", paired=True)


def test_no_test_sites_is_admissible_everywhere() -> None:
    assert _validate(None, dataset_type="npy_slice", paired=True) == frozenset()


# --- the stamp -----------------------------------------------------------------------------


def test_stamp_lists_the_sites_each_split_saw() -> None:
    stamp = split_sites_stamp(
        [TRAIN[0], TRAIN[2]],
        [VAL[0]],
        [TRAIN[1], VAL[1]],
        declared_test_sites=["TEST_X"],
        holdout_site="hosp_b",
    )
    assert stamp == {
        "train": ["hosp_a", "site_10"],
        "val": ["hosp_b"],
        "test": ["test_x"],
        "declared_test_sites": ["test_x"],
        "holdout_site": ["hosp_b"],
        "resolver": SITE_RESOLVER,
    }
