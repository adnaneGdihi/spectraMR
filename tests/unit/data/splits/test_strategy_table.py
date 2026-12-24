"""``strategy_for`` emits only dicts the crate accepts, and each ``data.split`` spelling lands once."""

from __future__ import annotations

import typing
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.split_domain import DataSplitConfigSchema
from spectramr.data.splits.strategy_table import (
    crate_select,
    hold_test_sites,
    pre_split_indices,
    random_strategy,
    site_holdout_strategy,
    strategy_for,
)

split_records = pytest.importorskip("spectramr_io").split_records


def _split(**kw):
    base = {
        "type": "auto",
        "validation_fraction": 0.2,
        "holdout_site": None,
        "train_sites": None,
        "test_sites": None,
        "holdout_subject": None,
        "loso_fold": None,
        "val_subjects": None,
        "test_subjects": None,
    }
    return SimpleNamespace(**{**base, **kw})


SUBJ = ["s1", "s1", "s2", "s3", "s4", "s5"]
SITE = ["A", "A", "B", "B", "C", "C"]
COLS = {"subject_id": SUBJ, "site": [s.casefold() for s in SITE], "split_hint": [None] * 6}


def test_random_is_the_default_and_carries_the_test_fraction():
    assert strategy_for(_split(), test_fraction=0.1) == {
        "kind": "random",
        "val_fraction": 0.2,
        "test_fraction": 0.1,
        "group_by_identity": True,
    }


def test_loso_site_holds_the_site_out_and_the_crate_accepts_it():
    s = strategy_for(_split(type="loso", holdout_site=" B ", test_sites=["C"]))
    assert s["held_out"] == ["b"] and s["test"] == ["c"] and "train_values" not in s
    train, val, test, _, _ = split_records(COLS, s, 1)
    assert val.tolist() == [2, 3] and test.tolist() == [4, 5] and train.tolist() == [0, 1]


def test_train_sites_restrict_the_pool_and_a_test_site_beside_them_is_refused():
    ok = strategy_for(_split(type="loso", holdout_site="b", train_sites=["a"]))
    assert ok["train_values"] == ["a"] and split_records(COLS, ok, 1)[0].tolist() == [0, 1]
    # Python dropped test sites after the train_sites filter, so this declaration held nothing out.
    with pytest.raises(ValueError, match="outside train_values"):
        split_records(
            COLS,
            strategy_for(
                _split(type="loso", holdout_site="b", train_sites=["a"], test_sites=["c"])
            ),
            1,
        )


def test_auto_with_a_holdout_site_is_a_site_loso():
    assert strategy_for(_split(holdout_site="b"))["axis"] == "site"


def test_loso_subject_by_fold_and_by_name():
    by_fold = strategy_for(_split(type="loso_subject", loso_fold=1))
    assert by_fold["fold"] == 1 and "held_out" not in by_fold
    by_name = strategy_for(_split(type="loso_subject", holdout_subject="S3"))
    assert by_name["held_out"] == ["s3"]
    assert split_records(COLS, by_name, 1)[1].tolist() == [3]


def test_subjects_is_a_pre_split_by_subjects():
    s = strategy_for(_split(type="subjects", val_subjects=["S2"], test_subjects=["s5"]))
    train, val, test, _, _ = split_records(COLS, s, 1)
    assert val.tolist() == [2] and test.tolist() == [5] and train.tolist() == [0, 1, 3, 4]


def test_hints_select_pre_split_by_hints():
    assert strategy_for(_split(type="manifest"), has_hints=True) == {
        "kind": "pre_split",
        "by": "hints",
    }


def test_unknown_type_raises_rather_than_degrading_to_random():
    with pytest.raises(ValueError, match="no spectramr_io strategy"):
        strategy_for(_split(type="kfold"))


def test_the_few_shot_select_is_the_crate_shape():
    few = SimpleNamespace(num_subjects=5, seed=None)
    split = _split(max_train_subjects=None, max_val_subjects=None, few_shot=few)
    assert crate_select(split, 2**64 - 1) == {"few_shot": (5, 2**64 - 1)}


def test_random_with_test_sites_holds_the_sites_out_and_carves_val_by_fraction() -> None:
    s = strategy_for(_split(type="random", validation_fraction=0.5, test_sites=["C"]))
    assert (s["axis"], s["held_out"], s["test"], s["val"]) == ("site", ["c"], "held", 0.5)
    train, val, test, _, _ = split_records(COLS, s, 1)
    assert test.tolist() == [4, 5] and sorted(train.tolist() + val.tolist()) == [0, 1, 2, 3]


def test_hints_win_on_every_non_subject_type() -> None:
    assert strategy_for(_split(type="manifest", holdout_site="b"), has_hints=True) == {
        "kind": "pre_split",
        "by": "hints",
    }


def test_test_site_strategy_holds_the_sites_out_as_val() -> None:
    s = hold_test_sites(_split(test_sites=[" C "]))
    assert split_records(COLS, s, 0)[1].tolist() == [4, 5]


def test_pre_split_indices_keeps_the_declared_sides() -> None:
    train, val, test, _, _ = split_records(COLS, pre_split_indices([3, 2]), 0)
    assert (train.tolist(), val.tolist(), test.tolist()) == ([0, 1, 4, 5], [2, 3], [])


def test_crate_select_carries_both_caps_and_the_train_draw_in_one_select() -> None:
    bare = _split(max_train_subjects=None, max_val_subjects=None, few_shot=None)
    assert crate_select(bare, None) is None
    capped = _split(max_train_subjects=3, max_val_subjects=2, few_shot=None)
    assert crate_select(capped, None) == {"caps": {"train": 3, "val": 2}}
    few = SimpleNamespace(num_subjects=2, seed=None)
    drawn = _split(max_train_subjects=None, max_val_subjects=2, few_shot=few)
    assert crate_select(drawn, 9) == {"caps": {"val": 2}, "few_shot": (2, 9)}
    with pytest.raises(ValueError, match="needs its seed"):
        crate_select(drawn, None)


def test_random_and_site_holdout_strategies_are_the_crate_shapes() -> None:
    assert random_strategy(0.2) == strategy_for(_split())
    s = site_holdout_strategy(" B ", train_values=["A"], test=["C"])
    declared = _split(type="loso", holdout_site="b", train_sites=["a"], test_sites=["c"])
    assert s == strategy_for(declared)
    assert site_holdout_strategy(["b"]) == {
        "kind": "leave_one_out",
        "axis": "site",
        "held_out": ["b"],
        "val": "held",
    }


@pytest.mark.parametrize(
    "split_type", typing.get_args(DataSplitConfigSchema.model_fields["type"].annotation)
)
def test_every_schema_split_type_has_a_strategy_or_a_named_refusal(split_type):
    split = _split(type=split_type, holdout_site="b", val_subjects=["s1"], loso_fold=0)
    assert strategy_for(split)["kind"] in {"random", "pre_split", "leave_one_out"}
