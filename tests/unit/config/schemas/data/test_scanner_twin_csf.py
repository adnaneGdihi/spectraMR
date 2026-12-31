"""``phase_contrast.csf``: what a scan of moving CSF takes and what it refuses, by name."""

import copy
from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_vessel_physics import loses_blood
from spectramr.config.schemas.data.scanner_twin_vessels import slab_blood

pytest.importorskip("spectramr_io.csf_slab", reason="needs a spectramr_io whose CSF moves")

SLAB = {"partitions": 8, "slice_mm": 4.0}
DEEP = {"partitions": 24, "slice_mm": 4.0}


def _config(csf: Any, *, block=None, patients=("brain/healthy",), **over):
    anatomies = sorted({p.split("/")[0] for p in patients})
    row: dict[str, Any] = {
        "item": "phase_contrast", "matrix": 128, "patients": list(patients),
        "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 40, "te_ms": 16, "flip_deg": 15}},
        "protocol_of": {a: ["pc"] for a in anatomies},
        "scanners": {"a": {"snr0": dict.fromkeys(anatomies, 6.0)}},
        "phase_contrast": {"heart_phases": 8, "csf": csf} | (block or {}),
    }  # fmt: skip
    return ScannerTwinConfigSchema(**copy.deepcopy(row | over))


@pytest.mark.parametrize(
    ("csf", "over", "match"),
    [
        ({}, {"patients": ("brain/healthy", "heart/healthy")}, "of a brain, not of \\['heart'\\]"),
        ({}, {"block": {"heart_phases": 1}}, "heart_phases above 1"),
        ({"slice_z_mm": -20}, {"block": {"volume": SLAB}}, "slice_z_mm is of one slice"),
        ({}, {"block": {"volume": SLAB, "speed_scale": [0.8, 1.2]}}, "blood rests.*speed_scale"),
        ({}, {"block": {"volume": SLAB, "vessel_physics": {"walls": True}}}, "vessel_physics"),
        ({"slice_z_mm": 9}, {"block": {"jet": {"vessel": "sagittal_sinus"}}}, "slice_z_mm.*jet"),
        ({"slice_z_mm": 9}, {"susceptibility": True}, "scanner_twin.susceptibility"),
        ({"aqueduct_mm": [1.9, 1.9]}, {}, "aqueduct_mm lies from -32 to -12 mm"),
        ({"fourth_ventricle": True}, {"block": {"volume": SLAB}}, "fourth_ventricle lies from -58"),
        ({"aqueduct_mm": [1.9, 1.9], "slice_z_mm": -20}, {"matrix": 64}, "cannot hold 1.9 mm"),
        ({"aqueduct_mm": [0, 1.9]}, {}, "too small"),
        ({"aqueduct_ul": [-1, 40]}, {}, "too small"),
        ({"subarachnoid_ul": [700, 600]}, {}, "low <= high"),
        ({"net_ml_min": [0, -0.5]}, {}, "low <= high"),
        ({"breath": {"phase": [0.5, 1.5]}}, {}, "0 <= low <= high <= 1"),
    ],
)  # fmt: skip
def test_what_moving_csf_has_no_model_of_is_refused(csf, over, match):
    with pytest.raises(ValueError, match=match):
        _config(csf, **over)


def test_it_is_served_in_a_slice_and_a_slab_and_is_off_by_default():
    drawn = {"aqueduct_mm": [1.9, 2.2], "fourth_ventricle": True}
    slab = _config(drawn, block={"volume": DEEP})
    assert slab_blood(slab) is None  # the blood rests
    assert "CSF" in loses_blood(slab.phase_contrast, "brain", "aqueduct")
    assert _config(drawn | {"fourth_ventricle": False, "slice_z_mm": -20.0})
    with_blood = _config({}, block={"speed_scale": [0.8, 1.2]})
    assert with_blood.phase_contrast.csf is not None
    assert "csf" not in stated(_config(None).phase_contrast)
