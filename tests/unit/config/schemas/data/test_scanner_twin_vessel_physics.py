"""``vessel_physics`` of the blood of a slab: what each option needs, and what it refuses at load."""

import copy
from types import SimpleNamespace
from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_vessel_nets import (
    CELLS_PER_PIXEL,
    NETS_OF,
    net_part,
    net_parts,
)
from spectramr.config.schemas.data.scanner_twin_vessel_physics import (
    moving_walls,
)
from spectramr.config.schemas.data.scanner_twin_vessels import lumen_moves

SPEED = {"systolic_cm_s": [80, 90], "diastolic_cm_s": [20, 30]}
JET = {"vessel": "aorta"}
#: Cells of 210 / (2 x 160) = 0.66 mm.
BRAIN = {"anatomy": "brain", "matrix": 160, "fov_mm": {"brain": 210}}


def _config(physics=None, *, volume=None, anatomy="abdomen", flow=None, images=None, **over):
    slab = {"partitions": 8, "slice_mm": 2.5} | (volume or {})
    row: dict[str, Any] = {
        "item": "phase_contrast",
        "patients": [f"{anatomy}/healthy"],
        "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4, "flip_deg": 15}},
        "protocol_of": {anatomy: ["pc"]},
        "scanners": {"a": {"snr0": {anatomy: 6.0}}},
        "phase_contrast": {"volume": slab, "heart_phases": 4} | (flow or {}),
    }
    if physics is not None:
        row["phase_contrast"]["vessel_physics"] = physics
    return ScannerTwinConfigSchema(**copy.deepcopy(row | over | (images or {})))


def test_options_left_off_are_not_in_a_record():
    plain = _config(flow={"speeds": {"aorta": SPEED}})
    assert not moving_walls(plain.phase_contrast)
    state = stated(plain.phase_contrast)
    assert not {"vessel_physics", "views"} & set(state)
    assert "layers_per_partition" not in state["volume"]
    assert not {"reversal_cm_s", "wave"} & set(state["speeds"]["aorta"])


def test_every_option_that_is_on_is_in_the_record():
    physics = {"walls": {"aorta": 0.1}, "turbulence": True, "branching": True}
    speeds = {"aorta": SPEED | {"reversal_cm_s": [10, 20]}}
    config = _config(physics, flow={"jet": JET, "views": 6, "speeds": speeds})
    state = stated(config.phase_contrast)
    assert state["vessel_physics"] == physics and state["views"] == 6
    assert state["speeds"]["aorta"]["reversal_cm_s"] == [10.0, 20.0]


@pytest.mark.parametrize(("walls", "moves"), [(True, True), ({"aorta": 0.1}, True), (False, False)])
def test_the_config_says_whether_masks_have_a_phase_axis(walls, moves):
    twin = _config({"walls": walls})
    assert lumen_moves(SimpleNamespace(dataset_type="scanner_twin", scanner_twin=twin)) is moves
    assert not lumen_moves(SimpleNamespace(dataset_type="flow_synthetic", scanner_twin=twin))


def test_a_volume_of_images_takes_branches_too():
    gre = {
        "family": "gradient_echo", "tr_ms": 10, "te_ms": 4, "flip_deg": 15, "ideal_spoiling": True,
    }  # fmt: skip
    base = {
        "item": "volume", "volume": {"partitions": 8, "slice_mm": 1.5}, "protocols": {"pc": gre},
        "phase_contrast": None,
    }  # fmt: skip
    flow = {"vessels": {"vessel_physics": {"branching": True}, "jet": {"vessel": "iliac_left"}}}
    assert _config(images=base | {"blood_flow": flow}).blood_flow.vessels.vessel_physics.branching
    with pytest.raises(ValueError, match=r"vessels.vessel_physics\.walls: they move over"):
        _config(images=base | {"blood_flow": {"vessels": {"vessel_physics": {"walls": True}}}})


def test_a_head_that_moves_is_scanned_with_its_blood():
    errors = {"motion": {"kind": "drift", "translation_mm": 1.0, "rotation_deg": 0.5}}
    config = _config(scanners={"a": {"snr0": {"abdomen": 6.0}, "errors": errors}})
    assert config.scanners["a"].errors.motion.translation_mm == 1.0


@pytest.mark.parametrize(
    ("args", "kwargs", "message"),
    [
        ({"turbulence": True}, {}, "vessel_physics.turbulence begins behind a stenosis"),
        ({"walls": True}, {"flow": {"heart_phases": 1}}, "walls: they move over the beat"),
        ({"walls": {}}, {}, "walls names no vessel"),
        ({"walls": {"aorta": 0.31}}, {}, r"a strain lies between 0 and 0.3, got \{'aorta': 0.31"),
        ({"walls": {"aorta": -0.1}}, {}, "a strain lies between"),
        ({"walls": {"iliac": 0.1}}, {}, r"walls: \['iliac'\] are not among"),
        ({"branching": True}, {"anatomy": "heart"}, r"there is no net for \['heart'\]"),
        ({"branching": True}, {"volume": {"slice_mm": 2.7}}, "at most 2.65 mm for every patient"),
        ({"branching": True}, {"flow": {"jet": {"vessel": "liver_vein"}}}, "'liver_vein' is not in"),
        # 4.6 mm less 60 % over the square root of 3.
        ({"branching": True}, {"flow": {"jet": {"vessel": "renal_left"}}}, "at most 1.06 mm"),
        ({"branching": True}, BRAIN | {"volume": {"slice_mm": 0.9}}, "circle_of_willis .* 0.86 mm"),
        ({"branching": True}, BRAIN | {"matrix": 96}, "gives 1.09 mm"),
        ({"branching": True}, BRAIN | {"volume": {"slice_mm": 0.8}, "flow": {"speeds": {"middle_cerebral_left": SPEED}}}, "are not vessels"),
        ({"unknown": 1}, {}, "unknown"),
        (None, {"flow": {"speeds": {"left_ventricle": SPEED | {"reversal_cm_s": [1, 2]}}, "volume": None}, "anatomy": "heart"}, "reversal_cm_s is of an artery"),
        (None, {"flow": {"volume": None, "vessel_physics": {"walls": True}}}, "read in a slab"),
        (None, {"flow": {"views": 6, "volume": None}}, "phase_contrast.views needs volume"),
        (None, {"flow": {"views": 6, "heart_phases": 1}}, "views needs heart_phases above 1"),
        (None, {"flow": {"views": 6, "line_sampling": "per_phase"}}, "views needs line_sampling"),
        (None, {"flow": {"views": 0}}, "views"),
        (None, {"volume": {"layers_per_partition": 0}}, "layers_per_partition"),
    ],
)  # fmt: skip
def test_what_does_not_go_together_is_refused_by_name(args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _config(args, **kwargs)


def test_thin_arteries_take_several_layers_to_a_partition():
    slab = {"slice_mm": 1.3, "layers_per_partition": 2}
    config = _config({"branching": True}, **BRAIN, volume=slab)
    assert config.phase_contrast.volume.layers_per_partition == 2


def test_the_names_and_the_cells_are_those_of_the_library():
    """What this file states without asking ``spectramr_io``, against it."""
    import inspect

    from spectramr_io import patient_volume, vessel_anatomy, vessel_flow

    assert (
        inspect.signature(patient_volume.render_volume).parameters["oversample"].default
        == CELLS_PER_PIXEL
    )
    first = {"brain": "basilar", "abdomen": "renal_left", "neck": "carotid_right.external"}
    for anatomy, (nets, names, kind, *_) in NETS_OF.items():
        if NETS_OF[anatomy].by_output:  # their cells and speeds are asked of aorta_anatomy
            continue
        assert kind in vessel_anatomy.COARSEST_MM and set(nets) <= set(names)
        assert set(names) <= set(vessel_flow.VESSELS)
        assert first[anatomy] in net_parts(anatomy)
        assert net_part(anatomy, first[anatomy])[0] in nets
