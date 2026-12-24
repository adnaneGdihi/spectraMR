"""F8 few-shot subsets: the seeded nested draw and its refusals (SPEC-LIFECYCLE-001)."""

import random

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.split_domain import DataSplitConfigSchema
from spectramr.data.splits.few_shot import (
    FewShotError,
    FewShotStamp,
    few_shot_seed,
    require_few_shot_route,
)
from spectramr.data.splits.site_split_apply import partition_pre_split

pytest.importorskip("spectramr_io")

#: 24 subjects; every third subject has three slices, so a subject is not a record.
POOL: list[dict] = [
    {"subject_id": f"sub{i:02d}", "primary_path": f"sub{i:02d}_{k}.h5"}
    for i in range(24)
    for k in range(3 if i % 3 == 0 else 1)
]

# --- declarations (green) ---------------------------------------------------------------


def test_few_shot_error_is_a_value_error() -> None:
    assert issubclass(FewShotError, ValueError)


def test_few_shot_stamp_keys() -> None:
    expected = {"num_subjects", "seed", "seed_origin", "pool_sha256", "selected"}
    assert FewShotStamp.__required_keys__ == expected


def test_an_explicit_seed_wins_over_the_derived_one() -> None:
    assert few_shot_seed(3, 99) == (3, "explicit")
    assert few_shot_seed(0, 99) == (0, "explicit")


def test_an_unset_seed_takes_the_derived_one() -> None:
    assert few_shot_seed(None, 99) == (99, "derived")


def test_an_unset_seed_with_nothing_derived_raises() -> None:
    with pytest.raises(FewShotError, match="unset"):
        few_shot_seed(None, None)


def test_the_schema_seed_is_optional() -> None:
    assert DataSplitConfigSchema(few_shot={"num_subjects": 5}).few_shot.seed is None
    with pytest.raises(ValidationError):
        DataSplitConfigSchema(few_shot={"num_subjects": 5, "seed": -1})


# Rewritten on purpose: the knob is mounted now that site_split_apply reads it (rule 8).
def test_few_shot_is_mounted_on_the_schema() -> None:
    few = DataSplitConfigSchema(few_shot={"num_subjects": 5, "seed": 0}).few_shot
    assert (few.num_subjects, few.seed) == (5, 0)
    with pytest.raises(ValidationError):
        DataSplitConfigSchema(few_shot={"num_subjects": 0, "seed": 0})


def select_few_shot(records, n, seed):
    """The crate draw as the load sites run it: train only, no caps."""
    split = DataSplitConfigSchema(few_shot={"num_subjects": n, "seed": seed})
    from spectramr.data.splits.site_split_apply import SiteSplitSink

    sink = SiteSplitSink()
    train, _ = partition_pre_split(split, records, [], sink, seed=0)
    return train, sink.few_shot["selected"]


def test_a_record_with_no_subject_id_is_refused() -> None:
    """A file name is not a subject: the draw reads the v1 subject_id column only."""
    with pytest.raises(ValueError, match=r"record 0 \('sub-01\.h5'\) carries no subject_id"):
        select_few_shot([{"primary_path": "sub-01.h5"}], 1, 0)


# --- the draw (spectramr_io; differs from the retired torch.randperm draw) -------------------


def test_the_draw_is_deterministic_and_within_the_pool() -> None:
    ids = {r["subject_id"] for r in POOL}
    _, a = select_few_shot(list(POOL), 5, 7)
    _, b = select_few_shot(list(POOL), 5, 7)
    assert a == b and len(a) == 5 and set(a) <= ids and a == sorted(a)


def test_one_in_five_in_twenty_for_one_seed() -> None:
    _, one = select_few_shot(list(POOL), 1, 3)
    _, five = select_few_shot(list(POOL), 5, 3)
    _, twenty = select_few_shot(list(POOL), 20, 3)
    assert (len(one), len(five), len(twenty)) == (1, 5, 20)
    assert set(one) <= set(five) <= set(twenty)


def test_input_order_does_not_change_the_subset() -> None:
    shuffled = list(POOL)
    random.Random(0).shuffle(shuffled)
    records_a, ids_a = select_few_shot(list(POOL), 5, 11)
    records_b, ids_b = select_few_shot(shuffled, 5, 11)
    assert ids_a == ids_b
    assert {r["primary_path"] for r in records_a} == {r["primary_path"] for r in records_b}


def test_every_record_of_a_selected_subject_is_kept() -> None:
    records, ids = select_few_shot(list(POOL), 24, 0)
    assert len(ids) == 24
    assert records == POOL


def test_more_subjects_than_the_pool_raises() -> None:
    with pytest.raises(ValueError, match="must lie in"):
        select_few_shot(list(POOL), 25, 0)


# --- refusals ------------------------------------------------------------------------------


def test_few_shot_with_max_train_subjects_is_refused_by_the_crate() -> None:
    """One owner: the schema validator was deleted, the crate refuses the pair in ``select``."""
    split = DataSplitConfigSchema(few_shot={"num_subjects": 2, "seed": 0}, max_train_subjects=2)
    with pytest.raises(ValueError, match="few_shot and a train subject cap are both declared"):
        partition_pre_split(split, list(POOL), [], None, seed=0)


def test_few_shot_on_a_self_indexed_type_raises() -> None:
    with pytest.raises(FewShotError, match="npy_slice"):
        require_few_shot_route("npy_slice")
    assert require_few_shot_route("kspace") is None
