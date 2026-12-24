"""``split_sites.json`` (SPEC-LIFECYCLE-001 H5): the hard write HPO's leak check reads."""

import json

import pytest

from spectramr.data.index.split_sites_record import (
    SPLIT_SITES_RECORD,
    read_split_sites,
    write_split_sites,
)
from spectramr.data.index.test_split_record import TEST_SPLIT_RECORD
from spectramr.data.splits.site_split import SITE_RESOLVER, SiteSplitError, split_sites_stamp


def _rec(path: str, site: str) -> dict:
    return {"primary_path": path, "subject_id": path, "metadata": {"site": site}}


def test_record_name() -> None:
    assert SPLIT_SITES_RECORD == "split_sites.json"
    assert SPLIT_SITES_RECORD != TEST_SPLIT_RECORD


def test_written_beside_test_split_and_lists_every_split(tmp_path) -> None:
    (tmp_path / TEST_SPLIT_RECORD).write_text("{}")
    stamp = split_sites_stamp(
        [_rec("a.h5", "hosp_a")],
        [_rec("b.h5", "hosp_b")],
        [_rec("c.h5", "hosp_c")],
        declared_test_sites=["hosp_c"],
        holdout_site=["hosp_b"],
    )
    path = write_split_sites(tmp_path, stamp)
    assert path == tmp_path / SPLIT_SITES_RECORD
    assert path.parent == (tmp_path / TEST_SPLIT_RECORD).parent
    stored = json.loads(path.read_text())
    assert (stored["train"], stored["val"], stored["test"]) == (["hosp_a"], ["hosp_b"], ["hosp_c"])
    assert stored["resolver"] == SITE_RESOLVER


def test_an_unwritable_run_dir_raises(tmp_path) -> None:
    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("")
    stamp = {
        "train": [],
        "val": [],
        "test": [],
        "declared_test_sites": [],
        "holdout_site": [],
        "resolver": SITE_RESOLVER,
    }
    with pytest.raises(OSError):
        write_split_sites(not_a_dir, stamp)


def test_a_stamp_missing_a_split_raises(tmp_path) -> None:
    with pytest.raises(SiteSplitError, match="test"):
        write_split_sites(tmp_path, {"train": [], "val": []})  # type: ignore[typeddict-item]
    assert not (tmp_path / SPLIT_SITES_RECORD).exists()


def test_declared_test_sites_require_the_build_to_have_stamped_them(tmp_path) -> None:
    from spectramr.data.index.split_sites_record import write_declared_split_sites
    from spectramr.data.splits.split_provenance import SplitProvenance

    assert write_declared_split_sites(tmp_path, None, SplitProvenance()) is None
    assert not (tmp_path / SPLIT_SITES_RECORD).exists()
    with pytest.raises(SiteSplitError, match="recorded no sites"):
        write_declared_split_sites(tmp_path, ["hosp_c"], SplitProvenance(split_hashes={}))
    stamp = split_sites_stamp(
        [_rec("a.h5", "hosp_a")],
        [],
        [_rec("c.h5", "hosp_c")],
        declared_test_sites=["hosp_c"],
        holdout_site=None,
    )
    path = write_declared_split_sites(tmp_path, ["hosp_c"], SplitProvenance(sites=stamp))
    assert json.loads(path.read_text())["test"] == ["hosp_c"]


def test_read_round_trips_and_refuses_a_missing_or_foreign_record(tmp_path) -> None:
    stamp = split_sites_stamp(
        [_rec("a.h5", "hosp_a")], [_rec("b.h5", "hosp_b")], [],
        declared_test_sites=["hosp_c"], holdout_site=["hosp_b"],
    )
    with pytest.raises(SiteSplitError, match="missing"):
        read_split_sites(tmp_path)
    write_split_sites(tmp_path, stamp)
    assert read_split_sites(tmp_path) == stamp
    (tmp_path / SPLIT_SITES_RECORD).write_text(json.dumps({"train": []}))
    with pytest.raises(SiteSplitError, match="not a SplitSitesStamp"):
        read_split_sites(tmp_path)
