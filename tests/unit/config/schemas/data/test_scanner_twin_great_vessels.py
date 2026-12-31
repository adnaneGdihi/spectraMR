"""What the great vessels of a thorax and the diseases of an aorta refuse at load."""

import copy
from typing import Any

import pytest
from pydantic import ValidationError

pytest.importorskip("spectramr_io.aorta_disease", reason="needs a spectramr_io with a thorax")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_chest_nets import chest_cell_mm
from spectramr.config.schemas.data.scanner_twin_great_vessels import DEFAULTS
from spectramr.config.schemas.data.scanner_twin_vessel_physics import (
    ScannerTwinVesselPhysicsSchema,
)

SLAB = {"partitions": 88, "slice_mm": 3.0}
NARROW = {"narrowing": [0.3, 0.4], "centre_mm": 10.0, "length_mm": 14}
LUNGS = {"tree": "pulmonary_arteries"}


def _ill(name, **more):
    return {"disease": {"name": name}, **more}


def _config(great, *, anatomy="thorax", matrix=128, physics=None, slab=None, **block):
    chosen: dict[str, Any] = {"branching": True} | (physics or {})
    if great is not None:
        chosen["great_vessels"] = great
    row: dict[str, Any] = {
        "item": "phase_contrast", "matrix": matrix, "fov_mm": {anatomy: 400.0},
        "patients": [f"{anatomy}/healthy"], "protocol_of": {anatomy: ["pc"]},
        "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4, "flip_deg": 15}},
        "scanners": {"a": {"snr0": {anatomy: 6.0}}},
        "phase_contrast": {"volume": slab or SLAB, "vessel_physics": chosen} | block,
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row))


@pytest.mark.parametrize(
    "great",
    [
        None,
        LUNGS,
        {"tree": "both", "helix": 0.3},
        _ill("dissection_a", helix=0.3),
        _ill("bicuspid_valve"),
        {"age_years": [20, 80]},
    ],
)
def test_a_thorax_loads(great):
    config = _config(great, physics={"sex": "drawn"}, profile="plug")
    assert config.phase_contrast.vessel_physics.great_vessels == (
        None if great is None else type(DEFAULTS)(**great)
    )


def test_an_abdomen_takes_the_aneurysm_of_its_own_aorta():
    slab = {"partitions": 64, "slice_mm": 2.5}
    assert _config(_ill("abdominal_aneurysm"), anatomy="abdomen", slab=slab)
    with pytest.raises(ValidationError, match="from the reference slice, outside the slab"):
        _config(_ill("abdominal_aneurysm"), anatomy="abdomen", slab=slab | {"partitions": 12})


@pytest.mark.parametrize(
    ("great", "message", "more"),
    [
        ({"age_years": [10, 20]}, "leaves 18 to 90", {}),
        ({"output_l_min": [6, 5]}, "low <= high", {}),
        ({"helix": 0.0}, "does not turn", {}),
        (_ill("coarctation") | {"disease": {"name": "coarctation", "severity": [0.5, 1.5]}}, "between 0 and 1", {}),
        ({"disease": {"name": "coarctation", "severity": [0.5, 0.2]}}, "low <= high", {}),
        ({}, "state branching", {"physics": {"branching": False}, "anatomy": "abdomen"}),
        ({"helix": 0.2}, "is of a thorax: none is listed", {"anatomy": "abdomen", "slab": {"partitions": 16, "slice_mm": 2.5}}),
        (_ill("abdominal_aneurysm", helix=0.2), "are of a thorax", {"anatomy": "abdomen", "slab": {"partitions": 64, "slice_mm": 2.5}}),
        ({"pulse_wave": True}, "heart_phases above 1", {}),
        (LUNGS | {"helix": 0.2}, "are of the aorta", {}),
        (_ill("abdominal_aneurysm"), "of the aorta of abdomen", {}),
        (LUNGS | _ill("dissection_a"), "are of the aorta, which tree", {}),
        (_ill("dissection_a"), "narrows the same aorta", {"jet": NARROW | {"vessel": "aorta"}}),
        (_ill("valve_stenosis"), "needs profile: plug", {"profile": "laminar"}),
        (LUNGS, "is not in pulmonary_arteries", {"jet": NARROW | {"vessel": "aorta"}}),
        ({}, "output_l_min sets the speeds", {"speeds": {"thoracic_aorta": {"systolic_cm_s": [80, 90], "diastolic_cm_s": [1, 2]}}}),
        ({}, "no strain of the arteries of a thorax", {"physics": {"walls": True}, "heart_phases": 4}),
        ({}, "not simulated in the net of a thorax", {"physics": {"swirl": None, "aneurysm": {"part": "aorta"}}}),
        ({}, "raise partitions or slice_mm", {"slab": {"partitions": 64, "slice_mm": 3.0}}),
        ({}, "need cells and layers of at most", {"matrix": 48}),
    ],
)  # fmt: skip
def test_what_has_no_place_is_refused(great, message, more):
    with pytest.raises(ValidationError, match=message):
        _config(great, **more)


@pytest.mark.parametrize("volume", [None, SLAB])
def test_a_slice_of_a_thorax_has_no_vessels(volume):
    """Its great vessels flow as nets, so a slice, and a slab without ``branching``, have none."""
    with pytest.raises(ValidationError, match=r"slab alone|branching"):
        _config(None, physics={"branching": False}, volume=volume)


def test_a_narrow_aorta_needs_finer_cells():
    plain = ScannerTwinVesselPhysicsSchema(branching=True)
    narrow = plain.model_copy(
        update={"great_vessels": type(DEFAULTS)(disease={"name": "coarctation"})}
    )
    assert chest_cell_mm(narrow) < chest_cell_mm(plain)
