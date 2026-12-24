"""``split_by_strategy`` is the one partition entry point: a seeded, subject-grouped disjoint cover."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from spectramr.data.splits.resolve import identity_column, split_by_strategy, subject_column
from spectramr.data.splits.strategy_table import random_strategy

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[4] / "src" / "spectramr"
PRIMITIVES = {
    "split_index",
    "split_index_three_way",
    "split_index_grouped",
    "split_index_three_way_grouped",
}
OWNERS = {"data/splits/resolve.py", "data/splits/split_utils.py"}
SEED = 1234


def _records(n_subjects: int, per_subject: int) -> list[dict]:
    return [
        {"subject_id": f"s{s}", "file_id": f"s{s}_{i}"}
        for s in range(n_subjects)
        for i in range(per_subject)
    ]


def _subjects(part: list[dict]) -> set[str]:
    return {r["subject_id"] for r in part}


class _Plan:
    def __init__(self, train: list, val: list, test: list) -> None:
        self.train, self.val, self.test = train, val, test


def resolve_split(items, val, test=0.0, *, seed, key=lambda r: r["subject_id"]) -> _Plan:
    """A random subject-grouped draw through the one owner."""
    columns = {"subject_id": identity_column(items, key)}
    train, v, t, _ = split_by_strategy(items, columns, random_strategy(val, test), seed, naming="release")
    return _Plan(train, v, t)


def _file_ids(plan: _Plan) -> list[list[str]]:
    return [[r["file_id"] for r in part] for part in (plan.train, plan.val, plan.test)]


@pytest.mark.parametrize("n_subjects", [2, 3, 7, 20])
@pytest.mark.parametrize("val", [0.0, 0.1, 0.3, 0.5])
def test_two_way_is_a_disjoint_cover_of_whole_subjects(n_subjects: int, val: float) -> None:
    recs = _records(n_subjects, 3)
    plan = resolve_split(recs, val, seed=SEED)
    assert plan.test == []
    assert sorted(r["file_id"] for r in plan.train + plan.val) == sorted(r["file_id"] for r in recs)
    assert not _subjects(plan.train) & _subjects(plan.val)
    assert plan.train
    if val == 0.0:
        assert plan.val == []


@pytest.mark.parametrize("n_subjects", [3, 7, 20])
@pytest.mark.parametrize("val,test", [(0.2, 0.2), (0.25, 0.0), (0.1, 0.3)])
def test_three_way_is_a_disjoint_cover_of_whole_subjects(
    n_subjects: int, val: float, test: float
) -> None:
    recs = _records(n_subjects, 2)
    plan = resolve_split(recs, val, test, seed=SEED)
    sides = [_subjects(p) for p in (plan.train, plan.val, plan.test)]
    assert not (sides[0] & sides[1]) and not (sides[0] & sides[2]) and not (sides[1] & sides[2])
    assert sorted(f for part in _file_ids(plan) for f in part) == sorted(r["file_id"] for r in recs)
    assert bool(plan.test) == (test > 0.0)


def test_one_seed_gives_one_partition() -> None:
    recs = _records(40, 2)
    assert _file_ids(resolve_split(recs, 0.2, 0.1, seed=SEED)) == _file_ids(
        resolve_split(recs, 0.2, 0.1, seed=SEED)
    )


def test_different_seeds_draw_different_partitions() -> None:
    recs = _records(200, 2)
    draws = {tuple(map(tuple, _file_ids(resolve_split(recs, 0.2, seed=s)))) for s in (1, 2, 3)}
    assert len(draws) == 3


def test_the_custom_key_is_honoured() -> None:
    recs = [{"g": "a", "i": 0}, {"g": "a", "i": 1}, {"g": "b", "i": 2}, {"g": "b", "i": 3}]
    plan = resolve_split(recs, 0.5, seed=SEED, key=lambda r: r["g"])
    assert len({r["g"] for r in plan.val}) == 1 and len(plan.val) == 2
    assert not {r["g"] for r in plan.train} & {r["g"] for r in plan.val}


def test_subject_column_is_the_records_subject_id_normalised() -> None:
    assert subject_column([{"subject_id": " Sub-01 "}, {"subject_id": 7}], "m.json") == ["sub-01", "7"]


@pytest.mark.parametrize("record", [{"primary_path": "/d/sub-01/x.h5"}, {"subject_id": ""}])
def test_subject_column_refuses_a_record_without_one_by_source_and_index(record) -> None:
    """No identity is read off a path: a BIDS label in the file name is not a subject_id."""
    with pytest.raises(ValueError, match=r"^m\.json: record 1 .*carries no subject_id"):
        subject_column([{"subject_id": "a"}, record], "m.json")


def test_a_one_subject_pool_with_validation_is_refused() -> None:
    with pytest.raises(ValueError):
        resolve_split(_records(1, 1), 0.5, seed=SEED)


def _primitive_callers(root: Path) -> list[str]:
    hits = []
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel in OWNERS:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            names = set()
            if isinstance(node, ast.ImportFrom):
                names = {a.name for a in node.names}
            elif isinstance(node, ast.Name):
                names = {node.id}
            elif isinstance(node, ast.Attribute):
                names = {node.attr}
            if names & PRIMITIVES:
                hits.append(rel)
                break
    return sorted(hits)


def test_no_module_outside_the_owners_calls_a_split_primitive() -> None:
    assert _primitive_callers(SRC) == []


@pytest.mark.parametrize(
    "source",
    [
        "from spectramr.data.splits.split_utils import split_index_grouped\n",
        "from spectramr.data.splits.split_utils import split_index\n",
        "from spectramr.data.splits import split_utils\nx = split_utils.split_index_three_way\n",
        "from spectramr.data.splits import split_utils\nx = split_utils.split_index_three_way_grouped\n",
        "def f():\n    from spectramr.data.splits.split_utils import split_index_grouped as g\n    return g\n",
    ],
)
def test_the_detector_catches_a_planted_caller(tmp_path: Path, source: str) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "planted.py").write_text(source)
    assert _primitive_callers(tmp_path) == ["data/planted.py"]


def _named(names: list[str]) -> tuple[list[dict], dict]:
    records = [{"subject_id": n.split("_")[0], "relative_path": f"d/{n}.h5"} for n in names]
    columns = {
        "subject_id": [r["subject_id"] for r in records],
        "relative_path": [r["relative_path"] for r in records],
    }
    return records, columns


def test_the_naming_rule_reaches_the_crate() -> None:
    """``2022061001_PD01`` is a patient only under ``m4raw``; ``scan`` is refused only there."""
    records, columns = _named([f"20220610{p:02d}_PD01" for p in range(1, 9)])
    strategy = random_strategy(0.25)
    train, val, _, _ = split_by_strategy(records, columns, strategy, SEED, naming="m4raw")
    assert len(train) + len(val) == 8


def test_a_name_the_m4raw_rule_cannot_read_is_refused_and_the_release_rule_keeps_it() -> None:
    """Planted: a non-M4Raw file name under ``naming="m4raw"``."""
    records, columns = _named(["scan_a", "scan_b", "scan_c", "scan_d"])
    columns["subject_id"] = ["a", "b", "c", "d"]
    split_by_strategy(records, columns, random_strategy(0.25), SEED, naming="release")
    with pytest.raises(ValueError):
        split_by_strategy(records, columns, random_strategy(0.25), SEED, naming="m4raw")
