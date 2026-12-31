"""``data.scanner_twin.saturation``: spreads of the pools and motion between the images."""

import copy
from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE, drop_options_left_off
from spectramr.config.schemas.data.scanner_twin_saturation import ScannerTwinSaturationSchema
from spectramr.config.schemas.data.scanner_twin_task import degradations

NEW = ("pool_cv", "pool_spatial_cv", "pool_length_mm", "motion", "table", "measured")
ROW: dict[str, Any] = {
    "item": "saturation",
    "matrix": 32,
    "patients": ["brain/healthy"],
    "protocols": {"mt": {"family": "gradient_echo", "tr_ms": 40, "te_ms": 8, "flip_deg": 8}},
    "protocol_of": {"brain": ["mt"]},
    "scanners": {
        "a": {"snr0": {"brain": 10.0}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
    },
    "saturation": {
        "scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0},
        "train": {"b1_ut": 5.0, "pulse_ms": 10.0},
        "solutes": [],
        "target": "mt_ratio",
    },
}


def _config(corrects=("noise",), more=None, **saturation):
    row = copy.deepcopy(ROW) | (more or {}) | {"corrects": list(corrects)}
    row["saturation"] |= saturation
    return ScannerTwinConfigSchema(**row)


@pytest.mark.parametrize(
    ("asked", "message"),
    [
        ({"pool_cv": 0}, "pool_cv: 0.0 varies nothing"),
        ({"pool_spatial_cv": {}}, "pool_spatial_cv: {} varies nothing"),
        ({"pool_cv": {"white_matter": {"bound_ratio": 0}}}, "varies nothing"),
        ({"pool_cv": "tables"}, "'table'"),
        ({"pool_cv": -0.1}, "at least 0"),
        ({"pool_cv": 0.45}, "too near zero"),
        ({"pool_cv": {"white": {"bound_ratio": 0.1}}}, "unknown labels .'white'"),
        ({"pool_cv": {"white_matter": {"bound_t2_us": 0.1}}}, "do not vary or are unknown"),
        ({"pool_spatial_cv": {"white_matter": {"amide_ratio": 0.1}}},
         r"pool_spatial_cv.white_matter: \['amide_ratio'\] belong to no pool"),
        ({"pool_length_mm": 15}, "is the length of pool_spatial_cv"),
        ({"pool_spatial_cv": 0.05, "pool_length_mm": 2}, r"must be in \[5"),
        ({"pool_spatial_cv": 0.05, "more": {"fov_mm": {"brain": 420.0}}}, "field of view"),
        ({"motion": {"walk_mm": 0, "walk_deg": 0, "jerk_rate": 0}}, "moves nothing"),
        ({"motion": {"through_plane": True}}, "Extra inputs"),
        ({"motion": {}}, r"puts \['motion'\] in the input"),
        ({"corrects": ["noise", "motion"]}, r"names \['motion'\], which no scanner"),
    ],
)  # fmt: skip
def test_what_is_refused_when_the_configuration_loads(asked, message):
    with pytest.raises(ValueError, match=message):
        _config(**asked)


@pytest.mark.parametrize("spread", ["table", 0.1, {"white_matter": {"bound_ratio": 0.2}}])
def test_a_spread_loads_in_each_of_its_forms(spread):
    row = _config(pool_cv=spread, pool_spatial_cv=spread, pool_length_mm=20).saturation
    assert (row.pool_cv, row.pool_spatial_cv, row.pool_length_mm) == (spread, spread, 20.0)


def test_motion_lands_where_corrects_says():
    shared = _config(motion={}, target="series")
    found = degradations(shared, shared.scanners["a"])
    assert "motion" in found["input_and_target"]
    for target in ("series", "mt_ratio", "bound_fraction"):
        alone = _config(("noise", "motion"), motion={}, target=target)
        assert "motion" in degradations(alone, alone.scanners["a"])["input_only"]


def test_the_options_leave_no_trace_when_off():
    for name in NEW:
        field = ScannerTwinSaturationSchema.model_fields[name]
        assert (field.default, field.json_schema_extra) == (None, LATE)
    row = _config().saturation
    dump = row.model_dump(mode="json")
    drop_options_left_off(row, dump)
    assert not set(NEW) & set(dump)
