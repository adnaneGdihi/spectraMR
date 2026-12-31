"""Refusals and the task of ``errors.line_terms``."""

import pytest

from spectramr.config.schemas.data.scanner_twin_line_terms import LineTermsSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from tests.unit.config.schemas.data._twin_configs import SE, one_scanner_config

CROSS = {"eddy_cross": [["x", "y", 0.05, 5.0]]}
DRIFT = {"field_drift": {"hz_per_s": 1.0}}
GRE = {"family": "gradient_echo", "tr_ms": 10, "te_ms": 4.6, "flip_deg": 15}
SLICE = {"item": "scan", "volume": None, "protocol": SE}
FSE = {
    "family": "fast_spin_echo",
    "tr_ms": 4000,
    "te_ms": 16,
    "echo_train": 4,
    "echo_spacing_ms": 8,
}


def _config(terms, scanner=None, protocol=None, errors=None, **twin):
    row = (errors or {}) | ({"line_terms": terms} if terms else {})
    base = {"item": "volume", "volume": {"partitions": 4}, "protocols": {"g": protocol or GRE},
            "protocol_of": {"brain": ["g"]}}  # fmt: skip
    return one_scanner_config({"errors": row, **(scanner or {})}, **base | twin)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({}, "is empty"),
        ({"eddy_cross": [["x", "y", 0.0, 5.0]]}, "is empty"),
        (DRIFT | {"warming": {"c_per_s": 1.0}}, "not both"),
        ({"eddy_b0": [["x", 1.0, 0.0]]}, "positive times"),
        ({"eddy_cross": [["x", "x", 0.1, 5.0]]}, "between two axes"),
        ({"field_drift": {}}, "changes nothing"),
        ({"warming": {"settling_c": [[1.0, -1.0]]}}, "positive times"),
    ],
)
def test_a_block_without_a_meaning_is_refused(row, message):
    with pytest.raises(ValueError, match=message):
        LineTermsSchema.model_validate(row)


@pytest.mark.parametrize(
    ("terms", "given", "message"),
    [
        (CROSS, {"volume": {"partitions": 4, "imaging": "engine"}}, "needs volume.imaging"),
        (CROSS, {"protocol": FSE}, "not for fast_spin_echo"),
        (DRIFT, {"protocol": GRE | {"averages": 2}}, "through averages"),
        (CROSS, {"blood_flow": {}, "patients": ["abdomen/healthy"], "protocol_of": {"abdomen": ["g"]},
                 "scanner": {"snr0": {"abdomen": 9}}}, "with blood_flow"),
        (CROSS, {"scanner": {"concomitant": True}}, "with concomitant"),
        (CROSS, {"item": "scan", "volume": None}, "read by item: volume, not by scan"),
        (DRIFT, SLICE | {"protocol": GRE}, "not a plain spin echo"),
        (DRIFT, SLICE | {"protocol": SE | {"averages": 2}}, "through averages"),
        (DRIFT, SLICE | {"scanner": {"concomitant": True}}, "concomitant fields of the scanner"),
        (DRIFT, SLICE | {"errors": {"gradient_delay_us": [1, 0, 0]}}, "another error"),
        (DRIFT, SLICE | {"susceptibility": True, "susceptibility_dephasing": True}, "dephasing"),
        (None, SLICE | {"errors": {"gradient_scale_error": [0.6, 0, 0]}}, "within 0.5"),
    ],
)  # fmt: skip
def test_what_the_library_does_not_serve_is_refused(terms, given, message):
    with pytest.raises(ValueError, match=message):
        _config(terms, **given)


def test_the_terms_are_errors_to_correct():
    target = {"scanner": {"b0_hz_max": 0.0, "acceleration": 1.0}}
    with pytest.raises(ValueError, match=r"\['drift', 'eddy'\]|\['eddy', 'drift'\]|'drift'"):
        _config(CROSS | DRIFT, corrects=["noise"], **target)
    assert _config(CROSS | DRIFT, corrects=["noise", "eddy", "drift"], **target).corrects


def test_the_draw_scales_them_and_an_unset_block_is_not_stated():
    draw = {"draw": {"scales": {"brain": {"eddy": [0.5, 2.0]}}}}
    assert _config(CROSS, errors=draw)
    with pytest.raises(ValueError, match="no error has a size to draw"):
        _config(DRIFT, errors=draw)
    plain = _config(None, errors={"eddy": [[0.01, 5.0]]})
    assert "line_terms" not in stated(plain)["scanners"]["a"]["errors"]


def test_a_slice_has_the_drift_in_closed_form_and_the_scale_of_its_gradients():
    off = {"b0_hz_max": 0.0, "acceleration": 1.0}
    config = _config(DRIFT, **SLICE, scanner=off, errors={"gradient_scale_error": [0.02, 0, 0]},
                     corrects=["noise", "drift", "gradient_scale"])  # fmt: skip
    errors = config.scanners["a"].errors
    assert errors.input_only and not errors.needs_engine and not config.scanners["a"].played
    with pytest.raises(ValueError, match=r"puts \['gradient_scale'\] in the input"):
        _config(None, **SLICE, scanner=off, errors={"gradient_scale_error": [0.02, 0, 0]},
                corrects=["noise"])  # fmt: skip
    plain = stated(_config(None, errors={"eddy": [[0.01, 5.0]]}))
    assert "gradient_scale_error" not in plain["scanners"]["a"]["errors"]
