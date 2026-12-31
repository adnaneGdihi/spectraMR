"""The published sizes of ``data.scanner_twin.functional``: what the schema refuses, and that an option
left off is in no digest."""

import copy

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated

ROW = {
    "matrix": 64,
    "item": "series",
    "patients": ["brain/healthy"],
    "fov_mm": {"brain": 224.0},
    "protocols": {
        "bold": {"family": "echo_planar", "tr_ms": 2000, "te_ms": 30, "flip_deg": 77}
    },
    "protocol_of": {"brain": ["bold"]},
    "scanners": {
        "a": {"snr0": {"brain": 20.0}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
    },
    "corrects": ["noise"],
}  # fmt: skip
LATER = {"bold": {"family": "echo_planar", "tr_ms": 2000, "te_ms": 60, "flip_deg": 77}}
REST = {"kind": "rest", "networks": 2}


def _config(functional, **over):
    return ScannerTwinConfigSchema(**copy.deepcopy(ROW | over), functional=functional)


@pytest.mark.parametrize(
    ("functional", "over", "match"),
    [
        ({"outside": "drop"}, {}, "read with networks only"),
        ({"reach_mm": 15}, {}, "read with networks only"),
        ({"networks": ["motor"], "radius_mm": 15}, {}, "networks reads reach_mm"),
        ({"networks": ["motor", "motor"]}, {}, "names one twice"),
        ({"networks": ["auditory"]}, {}, "default_mode"),
        ({"networks": ["motor"], "regions": 2}, {}, "networks reads reach_mm"),
        ({"networks": ["motor"], "paradigm": REST}, {}, "networks names 1"),
        (
            {"networks": ["motor", "visual"], "paradigm": REST | {"regions_per_network": 3}},
            {},
            "regions_per_network is not read",
        ),
        ({"amplitude_per_s": "published", "paradigm": REST}, {}, "is that of a task"),
        ({"hrf": "published", "paradigm": REST}, {}, "hrf is not read by paradigm rest"),
        ({"amplitude_spread": [0.2, 1.0]}, {}, "amplitude_spread"),
        ({"paradigm": {"kind": "rest", "networks": 3, "between": -0.6}}, {}, "at least"),
        ({"paradigm": {"kind": "rest", "networks": 1, "between": 0.2}}, {}, "between"),
        ({"nuisance": {"motion": {"kind": "adults", "walk_mm": 0.2}}}, {}, "does not read"),
        ({"nuisance": {"motion": {"kind": "elderly"}}}, {}, "children"),
        ({"nuisance": {"noise": {"ratio": "krueger"}}}, {}, "kruger_2001"),
        ({"nuisance": {"noise": {"ratio": 1.5}}}, {}, "< 1"),
        ({"nuisance": "published"}, {"field_t": 0.35}, "measured from 0.5 to 7.0 T"),
        ({"amplitude_per_s": "published"}, {"field_t": 9.4}, "measured from 0.5 to 7.0 T"),
        ({"nuisance": {"noise": {"ratio": "kruger_2001"}}}, {"field_t": 7.0}, "at 3 T"),
        ({}, {"play_sum": "pixels"}, "shared"),
        ({"veins": {"spin_echo": 1.0}}, {}, "spin_echo: read by none"),
        ({"veins": {"reach_mm": 20}}, {}, "reach_mm is not read without vessels"),
        ({"veins": {"vessels": ["sagittal_sinus"], "share": 0.2}}, {}, "share is not read with"),
        ({"veins": {"vessels": ["middle_cerebral_left"]}}, {}, "sagittal_sinus"),
        ({"balloon": {"transit_s": 0.1}}, {}, "0.5"),
        ({"echo_times_ms": [30]}, {}, "at least 2"),
        ({"echo_times_ms": [20, 90]}, {}, "begin at te_ms"),
        ({"echo_times_ms": [30, 20]}, {}, "rising"),
        ({"echo_times_ms": [30, 40]}, {}, "protocols.bold"),
        ({"echo_times_ms": [60, 70]}, {"matrix": 32, "protocols": LATER}, "raise the gaps"),
        ({}, {"field_t": 0.35}, "r2_prime published, or unset: measured from 0.5"),
        ({}, {"r2_prime": {"white_matter": 9.0}}, "not by series"),
        ({}, {"r2_prime": "measured"}, "published"),
    ],
)
def test_what_is_not_read_or_not_measured_is_refused(functional, over, match):
    with pytest.raises(ValueError, match=match):
        _config(functional, **over)


def test_an_assumed_dephasing_holds_at_any_field():
    assert _config({}, r2_prime="assumed", field_t=0.35).r2_prime == "assumed"


def test_shared_is_for_a_series():
    row = copy.deepcopy(ROW) | {"item": "scan", "play_sum": "shared"}
    del row["corrects"]
    with pytest.raises(ValueError, match="play_sum: shared"):
        ScannerTwinConfigSchema(**row)


def test_the_sizes_of_a_walk_need_its_name():
    with pytest.raises(ValueError, match=r"walk_mm.*kind: walk does"):
        _config({"nuisance": {"motion": {"walk_mm": 0.2}}})
    assert _config({"nuisance": {"motion": {"kind": "walk", "walk_mm": 0.2}}})


def test_options_left_off_are_not_stated():
    late = {
        "networks", "reach_mm", "outside", "relative_amplitudes", "amplitude_spread", "hrf", "veins",
        "balloon", "echo_times_ms",
    }  # fmt: skip
    plain = stated(_config({"nuisance": {"motion": {}}}))
    assert not late & set(plain["functional"]) and "play_sum" not in plain
    nuisance = plain["functional"]["nuisance"]
    assert "noise" not in nuisance and nuisance["motion"]["kind"] == "adults"
    on = stated(_config({"hrf": "published", "veins": {}}, play_sum="shared"))
    assert on["functional"]["hrf"] == "published" and on["play_sum"] == "shared"
    # The stated configuration is the same one again.
    assert stated(ScannerTwinConfigSchema(**on)) == on
