"""``held_out_eval_provenance`` at its own module (split out of ``held_out_pass``)."""

from __future__ import annotations

from spectramr.infrastructure.training.held_out_plan import held_out_eval_provenance
from tests.unit.infrastructure.training.test_held_out_pass import _config, _Stub


def test_nothing_declared_records_no_plan():
    assert held_out_eval_provenance(_config(None), _Stub(None)) is None


def test_a_severity_grid_is_recorded_with_its_levels():
    stub = _Stub([1.5, 2.0])
    record = held_out_eval_provenance(stub.config, stub)
    assert record["severity"]["levels"] == [1.5, 2.0]
    assert record["split"] == "val"
