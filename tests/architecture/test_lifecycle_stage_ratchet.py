"""SPEC-LIFECYCLE-001 X1/X4 ratchet: the set of strategies with no ``lifecycle_stage`` only shrinks."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.validation.witness import get_witness_registry
from spectramr.infrastructure.validation.witness.checks.lifecycle_baseline import (
    UNANNOTATED_STRATEGY_BASELINE as BASELINE,
)
from spectramr.infrastructure.validation.witness.checks.lifecycle_checks import (
    check_lifecycle_declarations,
    strategy_capability_table,
)


@pytest.fixture(scope="module")
def table():
    classes, broken = strategy_capability_table()
    assert broken == [], [v.message for v in broken]
    return classes


def test_every_unannotated_strategy_is_on_the_baseline_and_every_baseline_entry_is_live(
    table,
) -> None:
    findings = check_lifecycle_declarations(
        table,
        registry=get_witness_registry(),
        config={},
        unannotated_baseline=BASELINE,
    )
    assert [v.message for v in findings] == []
    assert set(table) >= BASELINE, sorted(BASELINE - set(table))


def test_a_new_unannotated_class_outside_the_baseline_fails(table) -> None:
    planted = {**table, "spectramr.planted.NewStrategy": next(iter(table.values())).__class__()}
    findings = check_lifecycle_declarations(
        planted, registry=get_witness_registry(), config={}, unannotated_baseline=BASELINE
    )
    assert any("spectramr.planted.NewStrategy" in v.message for v in findings)


def test_annotating_a_baselined_class_without_shrinking_the_baseline_fails(table) -> None:
    annotated = next(k for k, c in table.items() if c.lifecycle_stage is not None)
    findings = check_lifecycle_declarations(
        table,
        registry=get_witness_registry(),
        config={},
        unannotated_baseline=BASELINE | {annotated},
    )
    assert any(annotated in v.message and "baseline" in v.message for v in findings)


def test_the_declared_stages_match_the_pretrain_objective_ruling(table) -> None:
    from spectramr.config.schemas.enums import LifecycleStage as S

    by_name = {k.rsplit(".", 1)[1]: c.lifecycle_stage for k, c in table.items()}
    pretrain = {n for n, s in by_name.items() if s is S.PRETRAIN}
    assert pretrain == {
        "MAEPretrainingStrategy",
        "MaskedPretrainingStrategy",
        "DINOPretrainingStrategy",
        "ContrastivePretrainingStrategy",
        "JEPAStrategy",
        "MultiContrastContrastiveStrategy",
    }
    assert {n for n, s in by_name.items() if s is None} == {k.rsplit(".", 1)[1] for k in BASELINE}
    assert by_name["ConformalCalibrationStrategy"] is S.CALIBRATE
    parents = (
        "ReconstructionTrainingStrategy",
        "GANTrainingStrategy",
        "DiffusionTrainingStrategy",
        "LoRAModulationStrategy",
    )
    assert {by_name[n] for n in parents} == {S.OBJECTIVE}
