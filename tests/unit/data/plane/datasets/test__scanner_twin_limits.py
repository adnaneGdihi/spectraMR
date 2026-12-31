"""Protocols held to limits of nerve stimulation and of RF. SIMULATED."""

from types import SimpleNamespace

import pytest

pytest.importorskip("spectramr_io.sequence_limits", reason="needs a spectramr_io with the limits")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_limits import within_limits
from spectramr.data.plane.datasets._scanner_twin_preflight import unplayable_protocols

GRE = {"family": "gradient_echo", "tr_ms": 50, "te_ms": 8, "flip_deg": 30}
_AXIS = {
    "tau_ms": [0.2, 0.03, 3],
    "weights": [0.4, 0.1, 0.5],
    "stim_limit_t_m_s": 30,
    "g_scale": 0.3,
}


def _config(limits, protocol=GRE, **twin):
    return ScannerTwinConfigSchema(
        matrix=32, patients=["brain/healthy"], protocols={"p": protocol}, protocol_of={"brain": ["p"]},
        sequence_limits=limits, **twin,
    )  # fmt: skip


def _report(limits, protocol=GRE):
    config = _config(limits, protocol)
    return within_limits(TwinScanner.for_item(config, serves_kspace=False), "brain", "p", 5.0)


@pytest.mark.parametrize("protocol", [GRE, {"tr_ms": 500, "te_ms": 20}])
def test_a_protocol_within_the_limits_is_reported(protocol):
    report = _report({"b1_ut": 100, "pns_percent": 1000}, protocol)
    assert 0 < report["b1_ut"] < 100 and 0 < report["pns_percent"] < 1000
    assert "not a safety check" in report["status"]


def test_without_limits_nothing_is_estimated():
    assert _report(None) == {}


@pytest.mark.parametrize(
    ("limits", "name"),
    [({"b1_ut": 0.5}, "b1_ut"), ({"b1rms_ut": 0.01}, "b1rms_ut"), ({"pns_percent": 1}, "pns_percent"),
     ({"pns_percent": 0.01, "hardware": dict.fromkeys("xyz", _AXIS)}, "pns_percent")],
)  # fmt: skip
def test_a_protocol_beyond_a_limit_is_refused_by_the_audit(limits, name):
    data = SimpleNamespace(scanner_twin=_config(limits), phase_contrast=None)
    (why,) = unplayable_protocols(data)
    assert "protocols.p" in why and name in why and "research estimates" in why


def test_the_ends_of_a_drawn_timing_are_held_to_the_limits():
    exposure = _report({"b1rms_ut": 100})["b1rms_window_ut"]
    limits = {"b1rms_ut": 1.1 * exposure}
    assert _report(limits)
    drawn = _config(limits, GRE | {"draw": {"tr_ms": [25, 50]}})
    with pytest.raises(ValueError, match=r"protocols\.p.*b1rms_ut"):
        TwinScanner.for_item(drawn, serves_kspace=False)
