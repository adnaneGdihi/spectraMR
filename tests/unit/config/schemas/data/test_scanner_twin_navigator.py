"""``physiology.navigator``: which scans read it and which windows never open."""

import copy

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated

GRE = {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15, "ecg_gated": True}


def _config(navigator, *, protocol=None, anatomy="heart", **body):
    row = {
        "patients": [f"{anatomy}/healthy"], "protocols": {"g": GRE | (protocol or {})},
        "protocol_of": {anatomy: ["g"]}, "scanners": {"a": {"snr0": {anatomy: 6}}},
        "physiology": body | ({} if navigator is None else {"navigator": navigator}),
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row))


def test_the_default_window_suits_the_default_patients():
    assert _config({}).physiology.navigator.window == 0.2
    assert "navigator" not in stated(_config(None).physiology)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"breathing": False}, "needs breathing: true"),
        ({"protocol": {"ecg_gated": False}}, "no protocol is ecg_gated"),
        ({"protocol": {"breath_hold": True}}, "nobody breathes"),
        ({"protocol": {"averages": 2}}, "not simulated over the averages"),
        ({"breath_s": (2.0, 5.5)}, "2 beats to a breath"),
        ({"breath_s": (1.0, 1.0), "rr_ms": (1000, 1000)}, "one beat to a breath"),
    ],
)
def test_what_nothing_reads_or_never_opens_is_refused(change, message):
    with pytest.raises(ValidationError, match=message):
        _config({}, **change)


def test_a_narrow_window_needs_a_rhythm_that_drifts():
    with pytest.raises(ValidationError, match="may never beat"):
        _config({"window": 0.1})
    assert _config({"window": 0.1}, breath_s=(4.6, 4.8), rr_ms=(1000, 1100))
