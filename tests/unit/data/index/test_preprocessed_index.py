"""``PreprocessedIndex._apply_split``: the seeded, subject-grouped partition of a preprocessed corpus."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.data.index.preprocessed_artifacts import PreprocessedSample
from spectramr.data.index.preprocessed_index import PreprocessedIndex


def _split(samples, split: str, validation_split: float = 0.2, split_seed=0):
    inst = PreprocessedIndex.__new__(PreprocessedIndex)
    return PreprocessedIndex._apply_split(inst, samples, split, validation_split, split_seed)


SAMPLES = [f"s{i}" for i in range(10)]


def test_apply_split_sides_are_a_disjoint_cover() -> None:
    train, val = _split(SAMPLES, "train"), _split(SAMPLES, "val")
    assert train and val
    assert sorted(train + val) == sorted(SAMPLES)
    assert not set(train) & set(val)


def test_apply_split_unknown_value_raises() -> None:
    with pytest.raises(ValueError, match="Unknown split value"):
        _split(SAMPLES, "test")


def test_apply_split_without_a_seed_raises() -> None:
    with pytest.raises(ValueError, match="split_seed"):
        _split(["s0", "s1"], "val", 0.5, None)


def test_apply_split_is_the_crate_partition() -> None:
    from spectramr.data.splits.declared_subjects import RELEASE
    from spectramr.data.splits.resolve import identity_column, split_by_strategy
    from spectramr.data.splits.split_utils import record_split_key
    from spectramr.data.splits.strategy_table import random_strategy

    columns = {"subject_id": identity_column(SAMPLES, record_split_key)}
    train, val, _, _ = split_by_strategy(SAMPLES, columns, random_strategy(0.2), 0, naming=RELEASE)
    assert (_split(SAMPLES, "train"), _split(SAMPLES, "val")) == (train, val)


def test_a_tiny_corpus_does_not_yield_an_empty_val_split() -> None:
    assert len(_split(["s0", "s1", "s2"], "val", 0.1)) == 1


def test_single_sample_corpus_raises_instead_of_emptying_a_split() -> None:
    with pytest.raises(ValueError):
        _split(["s0"], "train")


def test_apply_split_keeps_each_subject_on_one_side() -> None:
    samples = [
        PreprocessedSample(f"subj{i // 2}", Path(f"in{i}.npy"), Path(f"tg{i}.npy"))
        for i in range(10)
    ]
    train, val = _split(samples, "train", 0.3), _split(samples, "val", 0.3)
    assert {s.subject_id for s in train}.isdisjoint({s.subject_id for s in val})
    assert len(train) + len(val) == 10


@pytest.mark.parametrize("attr", ["contrasts", "sessions"])
def test_init_assigns_each_filter_exactly_once(attr: str) -> None:
    """A second write 45 lines on would silently discard whatever the first one computed."""
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(PreprocessedIndex.__init__)))
    writes = [
        node
        for node in ast.walk(tree)
        for target in getattr(node, "targets", [])
        if isinstance(node, ast.Assign)
        and isinstance(target, ast.Attribute)
        and target.attr == attr
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    ]
    assert len(writes) == 1, f"self.{attr} is assigned {len(writes)}x in __init__"


@pytest.mark.parametrize("kw", [{"sessions": ["01"]}, {"target_sessions": ["01"]}])
def test_session_filters_are_refused_now_that_no_manifest_carries_a_session(tmp_path, kw) -> None:
    with pytest.raises(ValueError, match="sessions"):
        PreprocessedIndex(tmp_path, **kw)
