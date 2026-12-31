"""Refusals and the tasks of ``scanners.*.session_drift``."""

from typing import Any

import pytest

pytest.importorskip("spectramr_io.scanner_session", reason="needs a spectramr_io with it")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

SE = {"tr_ms": 500, "te_ms": 15}


def _config(scanner: dict[str, Any], **twin: Any) -> ScannerTwinConfigSchema:
    row = {"snr0": {"brain": 9}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1.0, 1.0)}
    base = {
        "matrix": 32, "n_coils": 2, "patients": ["brain/healthy"], "protocols": {"p": SE},
        "protocol_of": {"brain": ["p"]}, "scanners": {"a": row | scanner},
    }  # fmt: skip
    return ScannerTwinConfigSchema.model_validate(base | twin)


TWO = {
    "item": "session", "protocols": {"p": SE, "q": {"tr_ms": 900, "te_ms": 60}},
    "protocol_of": {"brain": ["p", "q"]},
}  # fmt: skip


@pytest.mark.parametrize(
    ("row", "twin", "message"),
    [
        ({}, TWO, "changes nothing"),
        ({"ppm_walk": -1.0}, TWO, "session_drift: .*not negative"),
        ({"ppm_per_hour": 9.0}, {}, "read by item: session, stack, not by scan"),
    ],
)
def test_a_drift_without_a_meaning_is_refused(row, twin, message):
    with pytest.raises(ValueError, match=message):
        _config({"session_drift": {"minutes_apart": 5.0} | row}, **twin)


def test_field_and_gain_are_tasks_of_their_own():
    row = {"minutes_apart": 5.0, "ppm_per_hour": 9.0, "gain_walk": [0.01, 0, 0]}
    with pytest.raises(ValueError, match=r"puts \['drift', 'gradient_scale'\] in the input"):
        _config({"session_drift": row}, corrects=["noise"], **TWO)
    assert _config({"session_drift": row}, corrects=["noise", "drift", "gradient_scale"], **TWO)
