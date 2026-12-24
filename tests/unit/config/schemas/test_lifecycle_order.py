"""SPEC-LIFECYCLE-001 X3: the legal-order table is closed, terminal at evaluate, final at calibrate."""

import pytest

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.lifecycle_order import LEGAL_PREDECESSORS, ROOT_STAGES

pytestmark = pytest.mark.unit

ALL = frozenset(LifecycleStage)


def test_every_stage_has_a_row():
    assert set(LEGAL_PREDECESSORS) == ALL


def test_no_row_names_an_unknown_stage():
    assert all(parents <= ALL for parents in LEGAL_PREDECESSORS.values())
    assert ROOT_STAGES <= ALL


def test_every_stage_is_reachable_from_a_root_or_is_declared_unreachable():
    reached = set(ROOT_STAGES)
    while True:
        grown = {c for c, parents in LEGAL_PREDECESSORS.items() if parents & reached} | reached
        if grown == reached:
            break
        reached = grown
    assert ALL - reached == {LifecycleStage.TUNE}


def test_evaluate_is_terminal():
    assert not any(LifecycleStage.EVALUATE in p for p in LEGAL_PREDECESSORS.values())


def test_tune_is_outside_stage_groups():
    assert LEGAL_PREDECESSORS[LifecycleStage.TUNE] == frozenset()
    assert not any(LifecycleStage.TUNE in p for p in LEGAL_PREDECESSORS.values())
    assert LifecycleStage.TUNE not in ROOT_STAGES


@pytest.mark.parametrize(
    "child",
    [
        LifecycleStage.PRETRAIN,
        LifecycleStage.OBJECTIVE,
        LifecycleStage.ADAPT,
        LifecycleStage.CONSOLIDATE,
        LifecycleStage.COMPRESS,
    ],
)
def test_no_weight_changing_stage_follows_calibrate(child):
    assert LifecycleStage.CALIBRATE not in LEGAL_PREDECESSORS[child]


def test_only_pretext_and_objective_are_roots():
    assert {LifecycleStage.PRETRAIN, LifecycleStage.OBJECTIVE} == ROOT_STAGES


def test_the_table_is_read_only():
    with pytest.raises(TypeError):
        LEGAL_PREDECESSORS[LifecycleStage.ADAPT] = frozenset()  # type: ignore[index]


def test_objective_may_follow_objective_but_pretrain_may_not_follow_it():
    # Ruling 2026-11-29: objective chains to objective; a pretext stage still never follows supervised weights.
    assert LifecycleStage.OBJECTIVE in LEGAL_PREDECESSORS[LifecycleStage.OBJECTIVE]
    assert LifecycleStage.OBJECTIVE not in LEGAL_PREDECESSORS[LifecycleStage.PRETRAIN]
