"""``scanner_twin.target_scan``: which configurations have a second, clean scanner for the target."""

import copy

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

PAIR = {
    "matrix": 32,
    "patients": ["brain/healthy"],
    "protocols": {"low": {"tr_ms": 2000, "te_ms": 100}, "high": {"tr_ms": 4000, "te_ms": 80}},
    "protocol_of": {"brain": ["low"]},
    "target_scan": {"field_t": 3.0, "protocol_for": {"low": "high"}},
    "scanners": {"a": {"snr0": {"brain": 20.0}}},
}


def _with(path, value):
    config = copy.deepcopy(PAIR)
    *hops, leaf = path.split("/")
    at = config
    for hop in hops:
        at = at.setdefault(hop, {})
    at[leaf] = value
    return config


def test_a_target_protocol_needs_no_protocol_of_entry():
    config = ScannerTwinConfigSchema.model_validate(PAIR)
    assert config.target_scan.intensity_quantile == 0.99
    assert ScannerTwinConfigSchema().target_scan is None


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("target_scan/field_t", 0.0, "greater than 0"),
        ("target_scan/quantile", 0.5, "Extra inputs"),
        (
            "target_scan/protocol_for",
            {"low": "high", "x": "none"},
            "which protocol_of does not play",
        ),
        ("protocol_of", {"brain": ["low", "high"]}, "names no target for \\['high'\\]"),
        (
            "target_scan/protocol_for",
            {"low": "high", "x": "high"},
            "which protocol_of does not play",
        ),
        ("scanners/a/target_scanner", "ideal", "does not combine with .*target_scanner: ideal"),
        ("protocols/low/target_averages", 4, "does not combine with .*target_averages"),
        ("susceptibility", True, "does not combine with .*susceptibility"),
        ("protocols/high/draw", {"te_ms": [70, 90]}, "a target protocol with draw"),
        ("protocols/spare", {"tr_ms": 500, "te_ms": 10}, "\\['spare'\\] are in no protocol_of"),
    ],
)
def test_what_a_clean_second_scanner_cannot_serve_is_refused(path, value, message):
    with pytest.raises(ValueError, match=message):
        ScannerTwinConfigSchema.model_validate(_with(path, value))


def test_an_unknown_target_protocol_is_refused():
    config = _with("target_scan/protocol_for", {"low": "none"})
    del config["protocols"]["high"]
    with pytest.raises(ValueError, match="names unknown protocols"):
        ScannerTwinConfigSchema.model_validate(config)


def test_a_patient_who_is_not_a_brain_is_refused():
    config = _with("patients", ["brain/healthy", "knee/healthy"])
    config["protocol_of"] = {"brain": ["low"], "knee": ["low"]}
    config["scanners"]["a"]["snr0"]["knee"] = 20.0
    with pytest.raises(ValueError, match="scans simulated brains"):
        ScannerTwinConfigSchema.model_validate(config)
