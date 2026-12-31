"""What ``data.scanner_twin.patient_field`` accepts."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

ROW = {
    "patients": ["brain/healthy"],
    "protocols": {"p": {"family": "gradient_echo", "tr_ms": 60, "te_ms": 5, "flip_deg": 20}},
    "protocol_of": {"brain": ["p"]},
}


def _config(b0_hz_max=0.0, **over):
    return ScannerTwinConfigSchema(
        **ROW, scanners={"a": {"snr0": {"brain": 9}, "b0_hz_max": b0_hz_max}}, **over
    )


@pytest.mark.parametrize("value", [None, "off"])
def test_nothing_is_asked_of_a_field_that_stays(value):
    assert _config(patient_field=value).patient_field == value


def test_a_moving_field_needs_a_field():
    with pytest.raises(ValueError, match=r"patient_field: tissue needs susceptibility: true\s"):
        _config(40.0, patient_field="tissue")
    assert _config(susceptibility=True, patient_field="tissue").patient_field == "tissue"


def test_an_unknown_value_is_refused():
    with pytest.raises(ValueError, match="patient_field"):
        _config(40.0, patient_field="head")
