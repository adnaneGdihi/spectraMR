"""``twin_plan`` (``data/plane/project/digital_twin_plan.py``) reads the plan off the owner's twin:
each enabled stage at ``_get_effective_cf``, the twin's levels, the scanner profile's quantities.
What the plane does not run raises by name. The plan's execution is tested in
spectramr_io's ``tests/test_degrade_twin_plan.py``."""

from __future__ import annotations

from dataclasses import replace

import pytest

from spectramr.data.plane.project.digital_twin_plan import STAGE_ORDER, twin_plan
from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.scanner_presets import M4RAW_03T

H, W = 16, 12
BASE = {"im_size": (H, W), "marker_type": "none", "mask_axis": "phase", "phase_encode_axis": -2}


def make(chain=(), **kw):
    flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
    flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain})
    return DigitalTwinSimulator(**{**BASE, **flags, **kw})


def test_the_plan_lists_the_enabled_stages_in_the_twins_order_and_always_the_noise():
    stages, _ = twin_plan(make(("eddy_current", "motion")))
    assert [s for s, _ in stages] == [s for s in STAGE_ORDER if s in ("motion", "eddy_current", "noise")]


def test_a_stage_takes_its_effective_severity_and_the_levels_are_the_twins():
    twin = make(
        ("motion", "b0"),
        progressive_degradations=["motion"],
        degradation_ranges={"motion": (0.2, 0.8)},
    )
    stages, levels = twin_plan(twin, cf=0.5)
    assert dict(stages) == pytest.approx({"motion": 0.5, "b0": 1.0, "noise": 1.0})
    assert levels["b0_strength"] == twin.b0_strength and levels["snr_min"] == twin.snr_range[0]
    assert "b0_field_scale" not in levels


def test_a_scanner_profile_adds_its_levels():
    twin = make(("b0_distortion", "chemical_shift"), scanner_profile=replace(M4RAW_03T))
    _, levels = twin_plan(twin)
    assert levels["b0_field_scale"] == pytest.approx(M4RAW_03T.b0_T / 3.0)
    assert levels["readout_bw_hz_per_px"] == M4RAW_03T.readout_bw_hz_per_px
    assert levels["chemical_shift_px"] == pytest.approx(twin.chemical_shift_pixels)
    assert levels["b0_shift_sequence"] == twin._b0_sequence


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"enable_motion": True, "motion_type": "periodic"}, "motion_type='periodic'"),
        ({"enable_motion": True, "motion_composite": ["rigid", "periodic"]}, "motion_composite"),
        ({"progressive_degradations": ["noise", "recon_apodization"]}, "registry axes"),
        ({"enable_undersampling": True, "mask_axis": "readout"}, "mask_axis resolving"),
        ({"enable_magic_angle": True, "marker_type": "cross"}, "marker_type='cross'"),
    ],
)
def test_options_the_plane_does_not_run_are_refused_by_name(kwargs, match):
    with pytest.raises(ValueError, match=match):
        twin_plan(DigitalTwinSimulator(**{**BASE, **kwargs}))


def test_a_caller_that_applies_the_registry_tail_gets_the_native_stages_only():
    twin = make(("gibbs",), progressive_degradations=["noise", "recon_apodization"])
    stages, _ = twin_plan(twin, registry_tail=True)
    assert [s for s, _ in stages] == ["gibbs", "noise"]


def test_markers_are_refused_by_name():
    with pytest.raises(ValueError, match="degradation_only=False"):
        twin_plan(make(), degradation_only=False)
