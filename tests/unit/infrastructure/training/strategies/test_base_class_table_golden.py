"""The class table of every strategy over ``BaseTrainingStrategy``, pinned ahead of the 4e split.

The table records what each strategy class declares (the ClassVars the base owns), which class
of its MRO owns each hook, and what the capability methods answer. A split that moves a
ClassVar out of the class body, loses a binding or changes an ownership read changes a row.
Regenerate with ``SPECTRAMR_REGEN_GOLDEN=1`` only for an intended behaviour change.
"""

from __future__ import annotations

import pytest

from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from tests.fixtures.golden_compare import check_golden, golden_mismatch

from ._base_class_table import class_table

GOLDEN = "strategies/base_class_table.json"


@pytest.fixture(scope="module")
def table() -> dict:
    return class_table()


def test_class_table_matches_the_golden(table) -> None:
    check_golden(GOLDEN, table)


def test_the_table_covers_the_strategies_and_the_classvars(table) -> None:
    assert len(table["classes"]) >= 150
    assert len(table["classvars"]) >= 30
    assert table["base_mro"][0] == "BaseTrainingStrategy"


def test_the_golden_goes_red_on_a_dropped_classvar(table, monkeypatch) -> None:
    """Rule 15: moving a ClassVar out of the class body, or losing a binding, is caught."""
    monkeypatch.delattr(BaseTrainingStrategy, "trains_nothing")
    assert golden_mismatch(GOLDEN, class_table())


def test_the_golden_goes_red_on_a_rebound_capability(table, monkeypatch) -> None:
    monkeypatch.setattr(
        BaseTrainingStrategy, "resolve_paradigm", classmethod(lambda cls, config: "planted")
    )
    assert golden_mismatch(GOLDEN, class_table())


def test_the_golden_goes_red_on_a_lost_train_step_owner(table, monkeypatch) -> None:
    monkeypatch.delattr(BaseTrainingStrategy, "train_step")
    assert golden_mismatch(GOLDEN, class_table())


def test_the_golden_goes_red_on_a_renamed_member(table, monkeypatch) -> None:
    monkeypatch.setattr(BaseTrainingStrategy, "planted_member", 1, raising=False)
    assert golden_mismatch(GOLDEN, class_table())
