"""``data.scanner_twin.quantity``: what a scan takes and refuses. SIMULATED."""

import pytest

pytest.importorskip("spectramr_io.lung_xenon", reason="needs a spectramr_io with these scans")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE, stated
from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema
from spectramr.config.schemas.data.scanner_twin_quantity import QUANTITIES
from spectramr.config.schemas.data.scanner_twin_task import degradations
from tests.unit.data.plane.datasets._quantity_items import SCANS, quantity_row

FAST = {"acceleration": 3.0}


def _config(name, **over):
    return ScannerTwinConfigSchema(**quantity_row(name, **over))


def test_the_block_is_late_and_every_scan_loads():
    field = ScannerTwinConfigSchema.model_fields["quantity"]
    assert field.default is None and field.json_schema_extra == LATE
    kinds = {_config(name).quantity.scan.kind for name in SCANS}
    assert kinds == set(QUANTITIES)
    assert stated(_config("sodium"))["quantity"]["scan"]["kind"] == "sodium"


def test_the_table_names_fields_of_a_protocol():
    known = set(ScannerTwinProtocolSchema.model_fields)
    for kind, row in QUANTITIES.items():
        assert {*row.unread, *row.fixed} <= known, kind
        assert not set(row.unread) & set(row.fixed), kind


REFUSED = [
    ("sodium", {"block": {"target": "kpl"}}, "target must be one of .*sodium_mm"),
    ("press", {"block": {"target": "series"}}, "must be one of .*concentrations"),
    ("sodium", {"scan": {"depth": 1}}, "Extra inputs"),
    ("sodium", {"scan": {"kind": "gold"}}, "gold"),
    ("sodium", {"corrects": None}, "corrects must name"),
    ("sodium", {"scan_sum": "separable"}, "scan_sum"),
    ("sodium", {"block": {"line_sampling": "per_image"}}, "per_image"),
    ("sodium", {"scanner": FAST}, "undersampling"),
    ("xenon", {"patients": ["brain/healthy"]}, "xenon images .*heart"),
    ("ventilation", {"patients": ["brain/healthy"]}, "ventilation images .*heart"),
    ("sodium", {"protocol": {"family": "radial"}}, "family is read by item: .*not by quantity"),
    (
        "carbon",
        {"protocol": {"family": "spin_echo_planar"}},
        "of family echo_planar, got spin_echo",
    ),
    ("carbon", {"protocol": {"flip_deg": 30}}, r"does not read \['flip_deg'\]"),
    ("t1rho", {"protocol": {"flip_deg": 40}}, "needs flip_deg: 90"),
    ("xenon", {"protocol": {"ideal_spoiling": False}}, "needs ideal_spoiling: True"),
    ("mega_press", {"scan": {"voxel": None}, "matrix": 16}, "set voxel"),
    ("press", {"protocol": {"family": "gradient_echo", "flip_deg": 30}}, "timed by a spin_echo"),
    ("press", {"scanner": FAST, "corrects": ["noise", "undersampling"]}, "measure every encode"),
    ("press", {"scanner": {"b0_hz_max": 0.0, "digitiser": {"bits": 8}}}, "digitiser is read by"),
    ("sodium", {"scanner": {"errors": {"eddy": [[0.02, 10.0]]}}}, "errors is read by"),
    (
        "thermometry",
        {"block": {"target": "series"}, "scan": {"drift_hz": 2.0}},
        "target: series has no drift",
    ),
    ("thermometry", {"scan": {"drift_hz": 2.0}}, "drift"),
]


@pytest.mark.parametrize(("name", "over", "message"), REFUSED)
def test_what_is_not_simulated_is_refused_by_name(name, over, message):
    with pytest.raises(ValueError, match=message):
        _config(name, **over)


def _errors(config):
    return degradations(config, config.scanners["a"])["input_only"]


def test_a_map_has_no_error_of_the_scanner_and_a_series_keeps_it():
    bent = {"b0_hz_max": 50.0}
    series = _config("sodium", block={"target": "series"}, scanner=bent)
    assert "b0" not in _errors(series)
    named = _config("sodium", scanner=bent, corrects=["noise", "b0"])
    assert "b0" in _errors(named)
    with pytest.raises(ValueError, match="b0"):
        _config("sodium", scanner=bent)
    drift = _config("thermometry", scan={"drift_hz": 2.0}, corrects=["noise", "drift"])
    assert "drift" in _errors(drift)
