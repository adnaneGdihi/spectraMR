"""``phase_contrast.flow_field``: what it states and what it refuses."""

import copy

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_vessel_physics import loses_blood
from spectramr.config.schemas.data.scanner_twin_vessels import slab_blood

SLAB = {"partitions": 8, "slice_mm": 4.0}


def _config(field=None, **block):
    row = {
        "matrix": 64, "fov_mm": {"abdomen": 256.0}, "item": "phase_contrast",
        "patients": ["abdomen/healthy"], "protocol_of": {"abdomen": ["pc"]},
        "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4.0, "flip_deg": 15}},
        "scanners": {"a": {"snr0": {"abdomen": 1e6}}},
        "phase_contrast": {"flow_field": {"file": "tube.npz"} | (field or {}), "heart_phases": 2} | block,
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row))


def test_a_file_replaces_the_vessels_of_a_slab_and_of_a_slice():
    assert slab_blood(_config(volume=SLAB)) is None
    row = _config(volume=SLAB).phase_contrast
    assert "may branch" in loses_blood(row, "abdomen", "flow_field")
    assert _config().phase_contrast.flow_field.rr_ms == 900.0


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ({"file": "tube.mat"}, "must end in one of"),
        ({"rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 2]]}, "must be a rotation"),
        ({"rotation": [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]}, "must be a rotation"),
    ],
)
def test_a_file_or_a_turn_that_cannot_be_read_is_refused(field, message):
    with pytest.raises(ValidationError, match=message):
        _config(field)


@pytest.mark.parametrize(
    ("name", "block"),
    [
        ("speeds", {"speeds": {"aorta": {"systolic_cm_s": [80, 90], "diastolic_cm_s": [5, 6]}}}),
        ("jet", {"jet": {"vessel": "aorta"}}),
        ("speed_scale", {"speed_scale": [0.9, 1.1]}),
        ("profile", {"profile": "plug"}),
        ("views", {"volume": SLAB, "views": 2}),
        ("vessel_physics", {"volume": SLAB, "vessel_physics": {"walls": True}}),
    ],
)
def test_what_a_file_sets_is_not_stated_beside_it(name, block):
    with pytest.raises(ValidationError, match=f"does not read {name}"):
        _config(**block)
