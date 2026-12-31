"""The registry of scanner twin item kinds."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data import scanner_twin_kinds as schema
from spectramr.data.plane.datasets import _scanner_twin_kinds as kinds
from spectramr.data.plane.datasets.scanner_twin import twin_cells


def test_a_registered_kind_is_built_and_names_its_cells(monkeypatch):
    monkeypatch.setattr(kinds, "ITEM_BUILDERS", dict(kinds.ITEM_BUILDERS))
    row = schema.ITEM_KINDS["session"]
    monkeypatch.setitem(schema.ITEM_KINDS, "probe_kind", row)

    @kinds.register_item_kind("probe_kind")
    def build(scanner, *, protocol, **seeds):
        return {"got": (scanner, protocol, seeds)}

    config = SimpleNamespace(
        item="probe_kind", scanners={"a": None}, protocol_of={"brain": ["t1w", "t2w"]}
    )
    scanner = SimpleNamespace(classes={"brain/healthy": ("brain", "healthy", None)})
    (cell,) = twin_cells(config, cast(Any, scanner))
    assert cell.protocol == "probe_kind"
    assert kinds.item_kind("probe_kind").build("s", protocol=cell.protocol, x=1)["got"] == (
        "s", "probe_kind", {"x": 1}
    )  # fmt: skip
    config.item = "scan"
    assert [c.protocol for c in twin_cells(config, cast(Any, scanner))] == ["t1w", "t2w"]
    with pytest.raises(ValueError, match="registered twice"):
        kinds.register_item_kind("probe_kind")(build)


def test_an_unknown_kind_is_refused_by_name():
    with pytest.raises(ValueError, match="'nope' is not one of"):
        kinds.item_kind("nope")


def test_every_kind_of_the_table_has_a_builder_and_no_other_is_taken():
    assert set(kinds.ITEM_BUILDERS) == set(schema.ITEM_KINDS)
    with pytest.raises(ValueError, match="has no row in ITEM_KINDS"):
        kinds.register_item_kind("nope")(print)


def test_a_session_row_of_a_contrast_enhanced_scan_holds_its_dose():
    from tests.unit.data.plane.datasets.test_scanner_twin_tissue import _scanner

    rows = {
        "pre": {"tr_ms": 500, "te_ms": 15},
        "post": {"tr_ms": 500, "te_ms": 15, "contrast_minutes": 2, "contrast_dose_mmol_kg": 0.2},
    }
    item = _scanner(rows, item="session").build(
        "session", patient_class="brain/tumour", preset="nominal", patient_seed=7, item_seed=8,
        coil_seed=9,
    )  # fmt: skip
    table = item["acquisition_params"]
    assert [row.get("contrast_dose_mmol_kg") for row in table] == [None, 0.2]
