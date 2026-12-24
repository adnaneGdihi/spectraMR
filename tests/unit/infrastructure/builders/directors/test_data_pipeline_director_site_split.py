"""``test_sites`` and ``few_shot`` through ``DataPipelineDirector`` on a synthetic multi-site manifest.

The real route: ``parse_fastmri_index`` -> ``ManifestLoader.load_fastmri_splits`` (LOSO through
the crate's site leave-one-out) -> ``site_split_apply`` -> the split guard, then ``split_sites.json``
written from the director's provenance and read back the way HPO's leak check reads it
(SPEC-LIFECYCLE-001 H5, F8). Only dataset construction and the queue are replaced.
"""

import json

import pytest

from spectramr.config.schemas.enums import SplitRole
from spectramr.data.index.split_sites_record import (
    SPLIT_SITES_RECORD,
    write_declared_split_sites,
)
from spectramr.data.splits.site_resolver import SITE_RESOLVER
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)
from tests.unit.infrastructure.builders.directors.test_data_pipeline_director_site_resolution import (
    _build,
    _item,
    _manifest,
    _settings,
)

_LOSO = "{type: loso, holdout_site: hosp_b, test_sites: [Hosp_C]"


def _items() -> list[dict]:
    hosp_a = [_item(f"a_sub{i:02d}", f"a{i}", site="hosp_a") for i in range(6)]
    hosp_b = [_item("b_sub10", "b0", site="Hosp_B"), _item("b_sub11", "b1", site="hosp_b")]
    hosp_c = [_item("c_sub20", "c0", site="hosp_c"), _item("c_sub21", "c1", site="HOSP_C")]
    return hosp_a + hosp_b + hosp_c


def _subjects(records: list[dict]) -> list[str]:
    return [r["subject_id"] for r in records]


def _crate_few_shot(records, n, seed):
    """The crate draw on ``records`` alone: the oracle for the selected subjects."""
    from spectramr_io import split_records

    ids = [r["subject_id"].casefold() for r in records]
    empty = {"kind": "pre_split", "by": "indices", "val": [], "test": []}
    train, _, _, selected, _ = split_records({"subject_id": ids}, empty, 0, {"few_shot": (n, seed)})
    return [records[i] for i in train], list(selected)


def test_loso_with_test_sites_and_few_shot_serves_and_stamps_the_declared_split(tmp_path) -> None:
    settings = _settings(
        tmp_path, _manifest(tmp_path, _items()), _LOSO + ", few_shot: {num_subjects: 2, seed: 3}}"
    )
    director = _build(settings)
    served = director.served_records
    assert len(set(_subjects(served["train"]))) == 2
    assert _subjects(served["val"]) == ["b0", "b1"]
    assert _subjects(director.site_test_records) == ["c0", "c1"]
    provenance = director.split_provenance
    assert provenance.sites == {
        "train": ["hosp_a"],
        "val": ["hosp_b"],
        "test": ["hosp_c"],
        "declared_test_sites": ["hosp_c"],
        "holdout_site": ["hosp_b"],
        "resolver": SITE_RESOLVER,
    }
    assert provenance.few_shot["selected"] == sorted(set(_subjects(served["train"])))
    assert set(provenance.split_hashes) == {"train", "val", "test"}
    # The draw is the one the crate makes on the six hosp_a subjects.
    _, expected = _crate_few_shot(
        [{"subject_id": f"a{i}", "primary_path": f"a_sub{i:02d}.h5"} for i in range(6)], 2, 3
    )
    assert provenance.few_shot["selected"] == expected


def test_split_sites_json_shows_hpo_no_test_site_in_train_or_val(tmp_path) -> None:
    settings = _settings(tmp_path, _manifest(tmp_path, _items()), _LOSO + "}")
    director = _build(settings)
    run_dir = tmp_path / "trial_0000"
    run_dir.mkdir()
    path = write_declared_split_sites(
        run_dir, settings.data.split.test_sites, director.split_provenance
    )
    assert path == run_dir / SPLIT_SITES_RECORD
    stored = json.loads(path.read_text())
    tests = {s.casefold() for s in settings.data.split.test_sites}
    for split in ("train", "val"):  # what check_trial_split_sites compares, case-folded
        assert tests.isdisjoint(s.casefold() for s in stored[split])
    assert stored["test"] == ["hosp_c"]


def test_a_subject_scanned_at_a_test_site_and_elsewhere_is_refused(tmp_path) -> None:
    items = [*_items(), _item("c_sub22", "a0", site="hosp_c")]  # a0 also trains at hosp_a
    settings = _settings(tmp_path, _manifest(tmp_path, items), _LOSO + "}")
    with pytest.raises(ValueError, match=r"more than one split \(train and test\)"):
        _build(settings)


def test_an_evaluation_copy_keeps_the_test_site_records(tmp_path) -> None:
    settings = _settings(tmp_path, _manifest(tmp_path, _items()), _LOSO + "}")
    director = DataPipelineDirector(settings)
    build = director._prepare_build(0, False, None, SplitRole.EVALUATION, False, False)
    assert "sites" not in build.stamps
    assert director.site_test_records == []
    assert "c1" in _subjects(build.train_index + build.val_index)


def test_a_test_site_without_a_record_in_the_pool_raises(tmp_path) -> None:
    split = "{type: loso, holdout_site: hosp_b, test_sites: [hosp_z]}"
    settings = _settings(tmp_path, _manifest(tmp_path, _items()), split)
    with pytest.raises(ValueError, match="hosp_z"):
        _build(settings)
