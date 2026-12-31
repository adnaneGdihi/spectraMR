"""Refusals of ``protocols.*.pulses``."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import options_set

GRE = {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20}
ARRAY = {"transmit": {"file": "tx.npz", "weights": [(1, 0), (0, 1)]}}
SLAB = {"item": "volume", "volume": {"imaging": "engine"}}


def _config(pulses, protocol=GRE, scanner=None, **twin):
    base = {
        "matrix": 32, "field_t": 3.0, "patients": ["brain/healthy"],
        "protocols": {"p": protocol | {"pulses": pulses}}, "protocol_of": {"brain": ["p"]},
        "scanners": {"a": {"snr0": {"brain": 9}, "acceleration": 1.0} | (scanner or {})},
    }  # fmt: skip
    return ScannerTwinConfigSchema.model_validate(base | twin)


@pytest.mark.parametrize(
    ("pulses", "more", "message"),
    [
        ({"excitation": {"cutoff": 0.1}}, {}, "slr does not read"),
        ({"inversion": {"design": "adiabatic", "bandwidth_hz": 900}}, {}, "needs bandwidth_hz and"),
        ({"inversion": {"design": "adiabatic", "tbw": 9}}, {}, "adiabatic does not read"),
        ({"slice_offset_mm": 5.0}, {}, "not slice_offset_mm 5"),
        ({}, SLAB | {"volume": {}}, "volume.imaging: closed_form"),
        (ARRAY, SLAB, "scanner_twin.volume"),
        (ARRAY, {"physiology": {}, "patients": ["heart/healthy"], "protocol_of": {"heart": ["p"]},
                 "scanners": {"a": {"snr0": {"heart": 9}}}}, "physiology"),
        ({}, {"play_sum": "tissues"}, "play_sum"),
        ({}, {"scanner": {"errors": {"slice_profile": "sinc"}}}, "slice_profile"),
        ({}, {"scanner": {"errors": {"eddy": [(0.01, 5.0)]}}}, "eddy"),
        (ARRAY, {"scanner": {"errors": {"motion": {"kind": "drift", "translation_mm": 1}}}}, "motion"),
        ({}, {"scanner": {"draw": {"offset_mm": {"low": 0, "high": 5}}}}, "draw.offset_mm"),
        ({}, {"item": "phase_contrast", "phase_contrast": {},
              "protocols": {"p": {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4, "flip_deg": 15,
                                  "pulses": {}}}}, "pulses"),
    ],
)  # fmt: skip
def test_what_full_pulses_do_not_serve_is_refused(pulses, more, message):
    with pytest.raises(ValueError, match=message):
        _config(pulses, **more)


def test_a_file_keeps_its_own_pulses():
    file = {"file": "a.seq"}
    assert _config({"slice_bins": 9}, file)
    with pytest.raises(ValueError, match="those of the file"):
        _config({"excitation": {}}, file)


def test_motion_and_an_offset_slice_are_served():
    moving = {"errors": {"motion": {"kind": "drift", "translation_mm": 1}}, "offset_mm": 5.0}
    config = _config({"slice_offset_mm": 5.0}, scanner=moving)
    row = options_set(config.protocols["p"], "sequence")
    assert row["pulses"]["slice_offset_mm"] == 5.0


def test_a_spin_echo_is_closed_until_its_pulses_are_played():
    row = {"tr_ms": 500, "te_ms": 20}
    config = _config({}, row)
    assert not config.protocols["p"].closed_form
    assert config.protocols["p"].model_copy(update={"pulses": None}).closed_form
