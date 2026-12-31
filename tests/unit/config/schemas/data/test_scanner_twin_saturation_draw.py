"""``data.scanner_twin.saturation.draw`` and the ranges of scanner and protocol of a saturation scan."""

import copy
from typing import Any

import pytest

pytest.importorskip("spectramr_io.saturation_scan", reason="needs a spectramr_io with saturation")

from spectramr.config.schemas.data import scanner_twin_saturation_ask as ask
from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_draw import drawn_values
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_saturation import ScannerTwinSaturationSchema
from spectramr.config.schemas.data.scanner_twin_saturation_draw import scan_corners

GRE = {"family": "gradient_echo", "tr_ms": 40, "te_ms": 8, "flip_deg": 8, "dummies": 20}
EPI = {"family": "echo_planar", "tr_ms": 3000, "te_ms": 40, "flip_deg": 90, "dwell_us": 4.0}
PAIR = {"scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0}, "solutes": [],
        "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "target": "mt_ratio"}  # fmt: skip
SERIES = PAIR | {"scan": {"kind": "cest", "offsets_ppm": [300.0, -3.5, 3.5]}, "target": "series"}


def _config(draw=None, protocol=None, preset=None, block=PAIR, corrects=("noise",), **knobs):
    row: dict[str, Any] = {
        "item": "saturation", "matrix": 32, "patients": ["brain/healthy"],
        "protocols": {"mt": GRE | (protocol or {})}, "protocol_of": {"brain": ["mt"]},
        "scanners": {"a": {"snr0": {"brain": 10.0}, "acceleration": 1.0, "b0_hz_max": 0.0,
                           "b1_range": [1, 1]} | (preset or {})},
        "corrects": list(corrects), "saturation": block | ({"draw": draw} if draw else {}),
    } | knobs  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"draw": {"b1_ut": None}}, "draws nothing"),
        ({"draw": {"b1_ut": [5, 5]}}, "b1_ut needs low < high"),
        ({"draw": {"gap_ms": [0, 1]}}, "Extra inputs"),
        ({"draw": {"b1_ut": [6, 9]}}, "5.0 is the nominal and must be in"),
        ({"draw": {"offset_hz": [-100, 3000]}}, "must not hold the water line"),
        ({"draw": {"offset_hz": [1000, 3000]}, "block": SERIES}, "magnetisation_transfer alone"),
        # Each of these is made at the nominal values and not at one corner of the ranges.
        ({"draw": {"pulse_ms": [5, 35]}}, "at the drawn .*35.* do not fit"),
        ({"draw": {"pulses": [1, 4]}}, "at the drawn .*4.* do not fit"),
        ({"draw": {"delay_ms": [0, 30]}}, "at the drawn .*30.* do not fit"),
        ({"draw": {"b1_ut": [0, 9]}}, "b1_ut must be positive"),
        ({"draw": {"pulses": [1, 2]},
          "block": PAIR | {"train": {"b1_ut": 5, "pulse_ms": 5, "pulses": 2, "gap_ms": 1}}},
         "gap_ms needs more than one pulse"),
        ({"protocol": {"draw": {"tr_ms": [15, 50]}}}, "at the drawn .*15.* do not fit"),
        ({"protocol": {"draw": {"te_ms": [8, 33]}}}, "at the drawn .*33.* do not fit"),
        ({"protocol": {"draw": {"tr_ms": [33, 50]}}, "draw": {"pulse_ms": [8, 27]}},
         "at the drawn .*33.*27.* do not fit"),
        ({"preset": {"draw": {"field_t": {"low": 1.0, "high": 4.0}}}}, "not at 1.0 T"),
        ({"preset": {"draw": {"field_t": {"low": 2.0, "high": 9.0}}}}, "not at 9.0 T"),
        ({"protocol": {"draw": {"averages": [1, 2]}}}, "averages is read by item"),
        ({"preset": {"draw": {"acceleration": [1.0, 2.0]}}}, "undersampling"),
        ({"preset": {"acceleration": 2.0, "center_fraction": 0.1,
                     "draw": {"line_pattern": ["random", "equispaced"]}},
          "block": SERIES | {"line_sampling": "per_image"},
          "corrects": ["noise", "undersampling"]}, "draw none"),
    ],
)  # fmt: skip
def test_a_range_no_scan_can_be_made_of_is_refused_at_load(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _config(**kwargs)


def test_a_range_of_every_kind_is_taken_and_named():
    config = _config(
        draw={"b1_ut": [3, 7], "pulse_ms": [8, 12], "pulses": [1, 2], "delay_ms": [0, 1],
              "offset_hz": [1500, 3000]},
        protocol={"tr_ms": 45, "draw": {"tr_ms": [40, 50], "te_ms": [7, 9], "flip_deg": [6, 15]}},
        preset={"draw": {"field_t": {"low": 1.5, "high": 7.0}, "acceleration": [1.0, 3.0]}},
        corrects=("noise", "undersampling"),
    )  # fmt: skip
    assert drawn_values(config) == [
        "scanner_twin.protocols.mt.draw", "scanner_twin.scanners.a.draw",
        "scanner_twin.saturation.draw",
    ]  # fmt: skip
    corners = list(scan_corners(config.protocols["mt"], config.saturation))
    assert len(corners) == 2 ** (3 + 5)
    assert {(p.tr_ms, s.train.pulses, s.scan.offset_hz) for p, s, _ in corners} == {
        (tr, n, hz) for tr in (40, 50) for n in (1, 2) for hz in (1500, 3000)
    }


def test_lines_drawn_per_image_from_a_range_of_accelerations():
    _config(
        block=SERIES | {"line_sampling": "per_image"},
        preset={"draw": {"acceleration": [1.0, 3.0]}}, corrects=("noise", "undersampling"),
        protocols={"mt": EPI},
    )  # fmt: skip


def test_the_corners_are_judged_once_an_anatomy_and_every_class_at_the_nominal(monkeypatch):
    seen = []
    library = ask.library("saturation_scan")

    class Counted:
        SaturationTrain, Readout = library.SaturationTrain, library.Readout

        @staticmethod
        def check_saturation(**kw):
            seen.append(kw["train"].pulse_ms)
            return library.check_saturation(**kw)

    monkeypatch.setattr(ask, "library", lambda name: Counted)
    _config(draw={"pulse_ms": [8, 12]}, patients=["brain/healthy", "brain/tumour"])
    assert seen == [8, 12, 8]


def test_the_ranges_stay_out_of_every_other_plan():
    field = ScannerTwinSaturationSchema.model_fields["draw"]
    assert field.json_schema_extra == LATE and field.default is None
