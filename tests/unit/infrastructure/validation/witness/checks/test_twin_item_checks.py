"""Planted item kinds for ``twin_item_is_read``: every kind but the reader's own is an error."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin_course import ScannerTwinCourseSchema
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.infrastructure.validation.witness.checks.twin_item_checks import twin_item_is_read
from spectramr.infrastructure.validation.witness.registry import Severity, get_witness_registry
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

COURSE: dict[str, Any] = {"kwargs": {"num_treatments": 4}}
AGENT: dict[str, Any] = {"agent": object()}


def _verdict(
    item: str, kwargs: Any = None, agent: Any = None, kind: str = "scanner_twin", course: Any = None
) -> Any:
    twin = SimpleNamespace(item=item, course=course)
    settings: Any = SimpleNamespace(
        data=SimpleNamespace(scanner_twin=twin, dataset_type=kind),
        training=SimpleNamespace(multi_parameter=SimpleNamespace(scan_agent=agent)),
        model=SimpleNamespace(model_kwargs=kwargs),
    )
    return twin_item_is_read(WitnessSubject.for_audit(None, settings))


@pytest.mark.parametrize(("reader", "needs"), [(COURSE, "course"), (AGENT, "session")])
@pytest.mark.parametrize("item", sorted(ITEM_KINDS))
def test_only_the_item_the_reader_needs_passes(item: str, reader: Any, needs: str) -> None:
    verdict = _verdict(item, **reader)
    assert verdict.passed is (item == needs)
    if item != needs:
        assert verdict.severity is Severity.ERROR
        assert f"item: {needs}, got {item!r}" in verdict.message


def test_a_treatment_the_network_has_no_input_for_is_an_error() -> None:
    course = ScannerTwinCourseSchema(treatments=["none", "chemoradiotherapy"])
    verdict = _verdict("course", {"num_treatments": 4}, course=course)
    assert not verdict.passed and "['chemoradiotherapy'] need" in verdict.message
    assert _verdict("course", {"num_treatments": 5}, course=course).passed
    assert _verdict("course", {"num_treatments": 4}, course=ScannerTwinCourseSchema()).passed


def test_other_networks_and_other_data_pass() -> None:
    assert _verdict("saturation").passed and _verdict("scan", **AGENT, kind="m4raw").passed


def test_it_is_registered() -> None:
    assert "twin_item_is_read" in {w.name for w in get_witness_registry().all()}
