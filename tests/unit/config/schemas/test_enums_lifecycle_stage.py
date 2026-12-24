"""Shape tests for ``LifecycleStage`` (SPEC-LIFECYCLE-001 X1)."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.enums import LifecycleStage

_EXPECTED = {
    "PRETRAIN": "pretrain",
    "OBJECTIVE": "objective",
    "CONSOLIDATE": "consolidate",
    "ADAPT": "adapt",
    "CALIBRATE": "calibrate",
    "COMPRESS": "compress",
    "TUNE": "tune",
    "EVALUATE": "evaluate",
}


def test_members_are_exactly_the_eight_stages() -> None:
    assert {m.name: m.value for m in LifecycleStage} == _EXPECTED


def test_members_are_str_valued() -> None:
    assert all(isinstance(m, str) for m in LifecycleStage)
    assert LifecycleStage.ADAPT == "adapt"


@pytest.mark.parametrize("value", list(_EXPECTED.values()))
def test_every_spelling_round_trips(value: str) -> None:
    assert LifecycleStage(value).value == value


@pytest.mark.parametrize("value", ["finetune", "Adapt", "", "pre-train"])
def test_an_unknown_spelling_raises(value: str) -> None:
    with pytest.raises(ValueError):
        LifecycleStage(value)
