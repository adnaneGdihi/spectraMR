"""The tissue options of ``data.scanner_twin``: what reads them, and what is refused."""

from typing import Any

import pytest

from spectramr.config.schemas.data import scanner_twin_tissue
from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_tissue import asl_pairs, dephasing_source

SP = {"tr_ms": 4000, "te_ms": 90}
GRE = {"family": "gradient_echo", "tr_ms": 100, "te_ms": 20, "flip_deg": 20}


def _config(protocols, **extra):
    base: dict[str, Any] = {
        "patients": ["brain/tumour"],
        "protocols": protocols,
        "protocol_of": {"brain": list(protocols)},
    }
    return ScannerTwinConfigSchema(**{**base, **extra})


@pytest.mark.parametrize(
    ("protocols", "extra", "match"),
    [
        ({"a": SP}, {"ivim": {}}, "ivim is read by a diffusion-weighted"),
        ({"a": SP}, {"r2_prime": {}}, "r2_prime is read by a gradient echo"),
        ({"a": GRE}, {"r2_prime": {"fat": 1.0}}, "unknown tissues.*fat"),
        ({"a": GRE}, {"r2_prime": {"white_matter": -1.0}}, "white_matter.*at least 0"),
        ({"a": GRE}, {"r2_prime": "measured"}, "'published', 'assumed' or 'off'"),
        ({"a": GRE}, {"r2_prime": "published", "field_t": 0.35}, "measured from 0.5 to 7.0 T"),
        ({"a": SP}, {"r2_prime": "assumed", "scan_sum": "separable"}, "scan_sum: separable takes"),
        ({"a": GRE}, {"susceptibility_shim": 1}, "shim needs susceptibility"),
        ({"a": SP}, {"diffusion_tensor": True}, "diffusion_tensor is read by"),
        ({"a": {**SP, "b_value": 800, "b_axis": "trace"}}, {}, "trace is read with"),
        ({"a": {**SP, "contrast_dose_mmol_kg": 0.2}}, {}, "does not read"),
        ({"a": {**SP, "asl_delay_s": 2.0}}, {}, "does not read"),
        (
            {"a": {**SP, "asl": "control"}, "b": SP},
            {"item": "session"},
            "one control and one label",
        ),
        (
            {"a": {**SP, "asl": "control"}, "b": {"tr_ms": 3000, "te_ms": 90, "asl": "label"}},
            {"item": "session"},
            "differ in asl only",
        ),
    ],
)
def test_an_option_nothing_reads_is_refused(protocols, extra, match):
    with pytest.raises(ValueError, match=match):
        _config(protocols, **extra)


def test_a_name_of_r2_prime_holds_for_any_anatomy_and_off_for_every_kind():
    knee = {"patients": ["knee/healthy"], "protocol_of": {"knee": ["a"]}}
    assert dephasing_source(_config({"a": SP}, r2_prime="published", **knee)) == "published"
    assert dephasing_source(_config({"a": SP}, r2_prime="assumed", field_t=0.1)) == "assumed"
    for given in ("off", None):
        assert dephasing_source(_config({"a": SP}, r2_prime=given)) is None
    assert dephasing_source(_config({"a": GRE}, r2_prime={})) is None


def test_the_pair_is_found_and_the_trace_axis_writes_as_x():
    cfg = _config(
        {
            "c": {**SP, "asl": "control"},
            "l": {**SP, "asl": "label"},
            "d": {**SP, "b_value": 800, "b_axis": "trace"},
        },
        item="session",
        diffusion_tensor=True,
    )
    assert asl_pairs(cfg, "brain") == ("c", "l")
    assert cfg.protocols["d"].options()["b_axis"] == "x"


@pytest.mark.parametrize(
    ("protocol", "extra", "found"),
    [
        (GRE, {}, "published"),
        (SP, {}, None),
        (GRE, {"r2_prime": "off"}, "off"),
        (GRE, {"r2_prime": {}}, {}),
        (GRE, {"field_t": 0.35}, None),
        (GRE, {"patients": ["brain/tumour", "knee/healthy"], "protocol_of": {"brain": ["a"], "knee": ["a"]}}, None),
    ],
)  # fmt: skip
def test_brains_with_a_gradient_echo_have_the_published_rates_unless_told(protocol, extra, found):
    config = _config({"a": protocol}, **extra)
    assert config.r2_prime == found
    # An old run without the option must not resume on the new data.
    assert ("r2_prime" in stated(config)) == (found is not None)


def test_the_default_is_never_a_name_that_is_refused(monkeypatch):
    config = _config({"a": GRE})
    assert _config({"a": GRE}, r2_prime=config.r2_prime) == config
    monkeypatch.setattr(scanner_twin_tissue, "_refusal", lambda *_: " is refused")
    assert _config({"a": GRE}).r2_prime is None
    with pytest.raises(ValueError, match="r2_prime: published is refused"):
        _config({"a": GRE}, r2_prime="published")
