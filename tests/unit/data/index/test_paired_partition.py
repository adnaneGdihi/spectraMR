"""Config-owned paired partition: subject-grouped, leak-free, unpaired never scored."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data import DataPairingConfigSchema, DataSplitConfigSchema
from spectramr.data.index.hint_partition import hint_partition
from spectramr.data.index.paired_partition import (
    base_contrast,
    build_partition_stamp,
    declares_carved_test,
    declares_hint_test,
    declares_test_set_in,
    holdout_site_on_paired_route,
    is_config_owned,
    paired_population,
    partition_paired_records,
    refuse_ignored_targets,
)
from spectramr.data.splits.split_leakage_partition import partition_leakage_report

SUBJECTS = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]


def _rec(subject: str, ses: str = "01", run: int = 1, status: str = "paired") -> dict:
    stem = f"/data/sub-{subject}/ses-{ses}/anat/run-{run}"
    return {
        "subject_id": subject,
        "file_id": f"sub-{subject}_ses-{ses}_run-{run}",
        "primary_path": f"{stem}/input.nii.gz",
        "target_path": f"{stem}/target.nii.gz" if status == "paired" else None,
        "pairing_status": status,
        "split_hint": "train",
    }


def _pool(unpaired_subjects: tuple[str, ...] = ()) -> list[dict]:
    """Two repeat scans per subject (ses-01 and ses-02), plus targetless records on some."""
    records = []
    for s in SUBJECTS:
        records.append(_rec(s, "01"))
        records.append(_rec(s, "02"))
    for s in unpaired_subjects:
        records.append(_rec(s, "03", status="unpaired_ulf"))
    return records


def _data(*, split: dict, enable_test: bool = False, test_frac: float = 0.0, unpaired_train=False):
    return SimpleNamespace(
        dataset_type="kspace",
        split=DataSplitConfigSchema(**split),
        pairing=DataPairingConfigSchema(unpaired_training=unpaired_train),
        enable_test_split=enable_test,
        test_split=test_frac,
    )


def _subjects_of(items: list[dict]) -> set[str]:
    return {r["subject_id"] for r in items}


def _assert_subject_disjoint(part) -> None:
    train, val, test = (_subjects_of(x) for x in (part.train, part.val, part.test))
    assert not (train & val) and not (train & test) and not (val & test)


def test_random_fraction_keeps_repeat_scans_together():
    data = SimpleNamespace(
        dataset_type="kspace",
        split=DataSplitConfigSchema(type="random", validation_fraction=0.2),
        pairing=DataPairingConfigSchema(),
        enable_test_split=True,
        test_split=0.2,
    )
    part = partition_paired_records(_pool(), data, split_seed=0)
    _assert_subject_disjoint(part)
    for subject in SUBJECTS:
        splits = {
            name
            for name, items in (("train", part.train), ("val", part.val), ("test", part.test))
            if any(r["subject_id"] == subject for r in items)
        }
        assert len(splits) == 1, f"subject {subject} straddles {splits}"


def test_an_m4raw_dataset_type_splits_on_the_paired_route_under_release_naming():
    data = SimpleNamespace(
        dataset_type="m4raw",
        split=DataSplitConfigSchema(type="random", validation_fraction=0.2),
        pairing=DataPairingConfigSchema(),
        enable_test_split=False,
        test_split=0.0,
    )
    part = partition_paired_records(_pool(), data, split_seed=0)
    _assert_subject_disjoint(part)
    assert part.val


def test_loso_subject_holds_out_one_subject_and_test_subjects_are_disjoint():
    data = _data(
        split={"type": "loso_subject", "loso_fold": 3, "test_subjects": ["08", "09"]},
    )
    part = partition_paired_records(_pool(), data, split_seed=0)
    assert _subjects_of(part.val) == {"04"}
    assert _subjects_of(part.test) == {"08", "09"}
    _assert_subject_disjoint(part)
    assert len(part.val) == 2  # both repeat scans of the held-out subject


def test_explicit_subject_lists_partition_and_stamp_lists():
    data = _data(split={"type": "subjects", "val_subjects": ["02"], "test_subjects": ["07"]})
    read = {"manifest_digest": "ab" * 32, "crate_version": "0.1.0"}
    part = partition_paired_records(_pool(), data, split_seed=0, index=[read])
    assert part.partition.subjects == {
        "train": sorted(set(SUBJECTS) - {"02", "07"}),
        "val": ["02"],
        "test": ["07"],
    }
    assert part.partition.records == {"train": 16, "val": 2, "test": 2}
    assert part.partition.manifest_digest == "ab" * 32
    assert part.partition.to_json()["index"] == [read]


def test_unpaired_records_never_enter_val_or_test():
    data = _data(split={"type": "subjects", "val_subjects": ["02"], "test_subjects": ["07"]})
    part = partition_paired_records(_pool(unpaired_subjects=("02", "07")), data, split_seed=0)
    assert all(r["pairing_status"] == "paired" for r in part.val + part.test)
    assert not any(r["pairing_status"] != "paired" for r in part.train)


def test_unpaired_enter_train_only_when_declared():
    data = _data(
        split={"type": "subjects", "val_subjects": ["02"]},
        unpaired_train=True,
    )
    part = partition_paired_records(_pool(unpaired_subjects=("03",)), data, split_seed=0)
    assert any(r["pairing_status"] == "unpaired_ulf" for r in part.train)


def test_unpaired_sessions_of_held_out_subjects_stay_out_of_train():
    data = _data(
        split={"type": "subjects", "val_subjects": ["02"], "test_subjects": ["07"]},
        unpaired_train=True,
    )
    part = partition_paired_records(_pool(unpaired_subjects=("02", "07", "03")), data, split_seed=0)
    _assert_subject_disjoint(part)
    assert {r["subject_id"] for r in part.train if r["pairing_status"] != "paired"} == {"03"}
    assert part.partition.unpaired_held_out_dropped == 2


def test_holdout_site_is_refused_on_paired_route():
    data = _data(split={"type": "random", "validation_fraction": 0.2, "holdout_site": "siteA"})
    with pytest.raises(ValueError, match="val_subjects"):
        partition_paired_records(_pool(), data, split_seed=0)


def test_two_subject_holdout_is_exclusive_validation_on_paired_route():
    data = _data(split={"type": "subjects", "val_subjects": ["01", "02"]})
    part = partition_paired_records(_pool(), data, split_seed=0)
    assert _subjects_of(part.val) == {"01", "02"}
    assert not _subjects_of(part.train) & {"01", "02"}
    assert part.test == []


# The refusals below are the crate's (spectramr_io.split_records); the route adds none of its own.
@pytest.mark.parametrize(
    "split,message",
    [
        ({"type": "subjects", "val_subjects": ["99"]}, r'held_out \["99"\] match no record'),
        (
            {"type": "subjects", "val_subjects": ["02"], "test_subjects": ["99"]},
            r'test_values \["99"\] match no record',
        ),
        ({"type": "loso_subject", "holdout_subject": "99"}, r'held_out \["99"\] match no record'),
        (
            {"type": "loso_subject", "holdout_subject": "05", "test_subjects": ["99"]},
            r'test_values \["99"\] match no record',
        ),
        ({"type": "loso_subject", "loso_fold": 10}, r"fold 10 but only 10 subjects are present"),
    ],
)
def test_the_crate_refuses_an_unknown_subject_or_fold(split, message):
    with pytest.raises(ValueError, match=message):
        partition_paired_records(_pool(), _data(split=split), split_seed=0)


@pytest.mark.parametrize(
    "split",
    [
        {"type": "loso_subject", "holdout_subject": "05", "test_subjects": ["05"]},
        {"type": "subjects", "val_subjects": ["05"], "test_subjects": ["05"]},
    ],
)
def test_the_crate_refuses_a_subject_in_both_validation_and_test(split):
    # The deleted `subjects` splitter put such a subject on BOTH sides; the crate refuses it.
    with pytest.raises(ValueError, match='"05" is both held out and a test value'):
        partition_paired_records(_pool(), _data(split=split), split_seed=0)


def test_declared_test_with_no_paired_test_record_raises():
    data = _data(
        split={"type": "subjects", "val_subjects": ["02"]},
        enable_test=True,
        test_frac=0.2,
    )
    with pytest.raises(ValueError, match="carves no paired test record"):
        partition_paired_records(_pool(), data, split_seed=0)


def test_record_without_subject_raises_instead_of_grouping_by_file():
    pool = _pool()
    pool.append({"file_id": "orphan", "primary_path": "/x/orphan.nii", "pairing_status": "paired"})
    data = _data(split={"type": "subjects", "val_subjects": ["02"]})
    named = r"m\.json: record 20 \('/x/orphan\.nii'\) carries no subject_id"
    with pytest.raises(ValueError, match=named):
        partition_paired_records(pool, data, split_seed=0, index=[{"source_path": "m.json"}])


@pytest.mark.parametrize("route", [partition_paired_records, hint_partition])
def test_a_sub_label_in_the_path_is_not_a_subject(route):
    """Subject identity is the v1 subject_id column only: a BIDS label is never read off a path,
    and nothing is written back onto the record."""
    pool = _pool()
    del pool[3]["subject_id"]
    split = {"type": "subjects", "val_subjects": ["02"]} if route is partition_paired_records else {}
    with pytest.raises(ValueError, match=r"record 3 .*sub-02.* carries no subject_id"):
        route(pool, _data(split=split), split_seed=0)
    assert "subject_id" not in pool[3]


def test_a_seeded_paired_partition_stamps_its_seed_and_a_named_one_does_not():
    split = {"type": "random", "validation_fraction": 0.2}
    random = _data(split=split, enable_test=True, test_frac=0.2)
    assert partition_paired_records(_pool(), random, split_seed=11).partition.seed == 11
    named = _data(split={"type": "subjects", "val_subjects": ["02"]})
    stamp = partition_paired_records(_pool(), named, split_seed=11).partition
    assert stamp.seed is None and "seed" not in stamp.to_json()


def test_is_config_owned_ignores_validation_fraction_on_auto():
    auto = _data(split={"type": "auto", "validation_fraction": 0.2})
    assert not is_config_owned(auto)
    assert is_config_owned(_data(split={"type": "loso_subject", "loso_fold": 0}))
    assert is_config_owned(_data(split={"type": "auto"}, enable_test=True, test_frac=0.1))


def _pairing(**kw):
    return SimpleNamespace(pairing=DataPairingConfigSchema(**kw))


def test_the_paired_population_keeps_the_two_crate_statuses_only():
    pool = _pool(unpaired_subjects=("03",))
    pool.append({**_rec("04", "09"), "pairing_status": None})  # a target or localizer record
    kept = paired_population(pool, _pairing())
    assert {r["pairing_status"] for r in kept} == {"paired", "unpaired_ulf"}
    assert len(kept) == len(pool) - 1


def test_an_unknown_pairing_status_is_refused():
    with pytest.raises(ValueError, match="pairing"):
        paired_population([_rec("01", status="half_paired")], _pairing())


def test_hf_resolution_has_no_v1_column_and_is_refused():
    with pytest.raises(ValueError, match="hf_resolution"):
        paired_population(_pool(), _pairing(hf_resolution="1mm"))


def test_the_contrast_filter_matches_the_base_name_before_the_field_tag():
    pool = [
        {**_rec("01"), "contrast": "T1w_64mT"},
        {**_rec("02"), "contrast": "T1w"},
        {**_rec("03"), "contrast": "T1w_acq-localizer_64mT"},
        {**_rec("04"), "contrast": "T2w_64mT"},
        {**_rec("05"), "contrast": "t1w_3T"},
    ]
    kept = paired_population(pool, _pairing(contrasts=["t1w"]))
    assert [r["subject_id"] for r in kept] == ["01", "02", "05"]


@pytest.mark.parametrize(
    ("name", "base"),
    [
        ("T1w_64mT", "T1W"),
        ("FLAIR_3T", "FLAIR"),
        ("T2w_0.55T", "T2W"),
        ("T1w", "T1W"),
        ("acq-highres_T1w_3T", "ACQ-HIGHRES_T1W"),
        ("T1w_64mT_x", "T1W_64MT_X"),
    ],
)
def test_base_contrast_strips_only_a_trailing_field_tag(name, base):
    assert base_contrast(name) == base


def test_a_paired_partition_is_leak_free():
    data = _data(split={"type": "subjects", "val_subjects": ["02"], "test_subjects": ["07"]})
    part = partition_paired_records(_pool(unpaired_subjects=("03",)), data, split_seed=0)
    assert part.partition.subjects["test"] == ["07"]
    assert partition_leakage_report(part.train, part.val, part.test).status == "clean"


def test_build_partition_stamp_counts_each_split():
    stamp = build_partition_stamp(
        route="split_hint",
        strategy="auto",
        train=[{"subject_id": "01"}],
        val=[{"subject_id": "02"}, {"subject_id": "02"}],
        test=[],
    )
    assert stamp.records == {"train": 1, "val": 2, "test": 0}
    assert stamp.subjects["val"] == ["02"]
    # The split_hint route records no unpaired counts, so its JSON carries the five keys only.
    assert list(stamp.to_json()) == ["route", "strategy", "index", "records", "subjects"]


def test_holdout_site_on_paired_route_reads_typed_and_raw_blocks() -> None:
    raw = {"source": {"paired_manifest_path": "m.json"}, "split": {"holdout_site": ["0001"]}}
    assert holdout_site_on_paired_route(raw) is True
    assert holdout_site_on_paired_route({**raw, "source": {"index_path": "i.json"}}) is False
    typed = SimpleNamespace(
        source=SimpleNamespace(paired_manifest_path="m.json"),
        split=DataSplitConfigSchema(type="loso", holdout_site="sub-0001"),
    )
    assert holdout_site_on_paired_route(typed) is True


@pytest.mark.parametrize("split_type", ["loso", "directory"])
def test_a_split_type_that_is_not_config_owned_is_refused(split_type) -> None:
    split = {"type": split_type}
    if split_type == "loso":
        split["holdout_site"] = None
    data = _data(split=split)
    with pytest.raises(ValueError, match="not a config-owned partition"):
        partition_paired_records(_pool(), data, split_seed=0)


# Characterisation oracle: the Python lookups the crate call replaced (loso_subject by fold or
# by name, explicit subject lists), restated so the equality stays a regression test.
def _python_lookup(pool: list[dict], split: dict) -> list[list[str]]:
    subjects = sorted({r["subject_id"] for r in pool})
    test_ids = set(split.get("test_subjects") or [])
    if split["type"] == "loso_subject":
        val_ids = {split.get("holdout_subject") or subjects[split.get("loso_fold") or 0]}
    else:
        val_ids = set(split.get("val_subjects") or [])
    sides = (
        [r for r in pool if r["subject_id"] not in val_ids | test_ids],
        [r for r in pool if r["subject_id"] in val_ids],
        [r for r in pool if r["subject_id"] in test_ids],
    )
    return [[r["file_id"] for r in side] for side in sides]


_SCRAMBLED = ["07", "02", "10", "05", "01", "09", "03", "08", "04", "06", "sub-a1", "sub-b2"]
_LOOKUPS = (
    [{"type": "loso_subject", "loso_fold": f} for f in range(len(_SCRAMBLED))]
    + [{"type": "loso_subject", "holdout_subject": s} for s in _SCRAMBLED]
    + [
        {"type": "loso_subject", "holdout_subject": "05", "test_subjects": ["08", "09"]},
        {"type": "loso_subject", "loso_fold": 3, "test_subjects": ["08", "sub-b2"]},
        {"type": "subjects", "val_subjects": ["02"], "test_subjects": ["07"]},
        {"type": "subjects", "val_subjects": ["01", "02", "sub-a1"]},
        {"type": "subjects", "val_subjects": ["10"], "test_subjects": ["03", "04"]},
        {"type": "subjects", "test_subjects": ["02"]},
    ]
)


@pytest.mark.parametrize("split", _LOOKUPS, ids=lambda s: "-".join(map(str, s.values())))
def test_the_crate_lookup_equals_the_python_lookup_it_replaced(split) -> None:
    # Interleaved sessions over a scrambled subject order, so record order is also pinned.
    pool = [_rec(s, f"0{k}") for k in (1, 2, 3) for s in _SCRAMBLED]
    part = partition_paired_records(pool, _data(split=split), split_seed=0)
    got = [[r["file_id"] for r in side] for side in (part.train, part.val, part.test)]
    assert got == _python_lookup(pool, split)


def test_a_lookup_ignores_the_seed() -> None:
    data = _data(split={"type": "loso_subject", "loso_fold": 4})
    ids = [
        [r["file_id"] for r in partition_paired_records(_pool(), data, split_seed=s).val]
        for s in (0, 1, 2**40)
    ]
    assert ids[0] == ids[1] == ids[2]


def test_subject_ids_match_case_and_whitespace_insensitively() -> None:
    data = _data(split={"type": "subjects", "val_subjects": [" SUB-A1 "]})
    pool = [_rec(s) for s in ("sub-a1", "sub-b2", "sub-c3")]
    assert _subjects_of(partition_paired_records(pool, data, split_seed=0).val) == {"sub-a1"}


def test_the_carved_test_side_is_declared_by_random_split_and_the_flag() -> None:
    raw = {"source": {"index_path": "knee.json"}, "split": {"type": "random"}, "enable_test_split": True}
    assert declares_carved_test(raw) and declares_test_set_in(raw) and not declares_hint_test(raw)
    assert not declares_carved_test({**raw, "enable_test_split": False})
    assert not declares_carved_test({**raw, "split": {"type": "manifest"}})
    paired = {**raw, "source": {"index_path": "k.json", "paired_manifest_path": "p.json"}}
    assert not declares_carved_test(paired)


def test_the_hint_test_side_is_declared_by_manifest_split_and_the_flag() -> None:
    raw = {
        "source": {"index_path": "m4raw.json"},
        "split": {"type": "manifest"},
        "enable_test_split": True,
    }
    assert declares_hint_test(raw) and declares_test_set_in(raw)
    assert not declares_hint_test({**raw, "enable_test_split": False})
    assert not declares_hint_test({**raw, "split": {"type": "random"}})
    assert not declares_hint_test({**raw, "source": {"paired_manifest_path": "p.json"}})
    typed = SimpleNamespace(
        source=SimpleNamespace(index_path="m4raw.json", paired_manifest_path=None),
        split=DataSplitConfigSchema(type="manifest"),
        enable_test_split=True,
    )
    assert declares_hint_test(typed)


@pytest.mark.parametrize("dataset_type", ["dicom", "nifti"])
def test_targets_of_single_volume_records_are_refused(dataset_type) -> None:
    alone, paired = {"primary_path": "a"}, {"primary_path": "a", "target_path": "b"}
    refuse_ignored_targets(dataset_type, [alone], [{**alone, "target_path": None}])
    with pytest.raises(ValueError, match=f"1 records .*{dataset_type!r} does not serve"):
        refuse_ignored_targets(dataset_type, [alone], [paired])
