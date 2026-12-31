"""``phase_contrast.volume``: what a velocity-encoded slab takes and what it refuses, by name."""

import copy
from typing import Any

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.config.schemas.data.scanner_twin_volume import slab_of

PC = {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4, "flip_deg": 15}
SPEED = {"systolic_cm_s": [80, 90], "diastolic_cm_s": [20, 30]}


def _config(block=None, *, volume=None, anatomy="heart", scanner=None, protocol=None, **over):
    slab = {"partitions": 8, "slice_mm": 3.0} | (volume or {})
    row: dict[str, Any] = {
        "item": "phase_contrast",
        "patients": [f"{anatomy}/healthy"],
        "protocols": {"pc": PC | (protocol or {})},
        "protocol_of": {anatomy: ["pc"]},
        "scanners": {"a": {"snr0": {anatomy: 6.0}} | (scanner or {})},
        "phase_contrast": {"volume": slab} | (block or {}),
    }
    return ScannerTwinConfigSchema(**copy.deepcopy(row | over))


@pytest.mark.parametrize("anatomy", ["heart", "abdomen", "brain"])
def test_the_anatomies_with_through_vessels_are_served(anatomy):
    config = _config(anatomy=anatomy, block={"heart_phases": 4, "line_sampling": "per_phase"})
    assert slab_of(config) is config.phase_contrast.volume
    assert config.phase_contrast.volume.readout_stride == 1


def test_a_slice_is_recorded_as_before():
    config = _config(block={"volume": None, "jet": {"vessel": "aorta"}})
    assert slab_of(config) is None
    state = stated(config.phase_contrast)
    assert "volume" not in state
    assert set(state["jet"]) == {"vessel", "narrowing", "peak_cm_s"}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"scanner": {"line_pattern": "equispaced"}}, "scanners.a.line_pattern: .* Poisson disk"),
        ({"scanner": {"errors": {"slice_profile": "played"}}}, "errors.slice_profile"),
        ({"protocol": {"min_amplitude": 0.01}}, "min_amplitude: phase_contrast.volume.imaging"),
        ({"susceptibility": True, "susceptibility_dephasing": True}, "susceptibility_dephasing"),
        ({"block": {"jet": {"vessel": "aorta", "peak_cm_s": [200, 250]}}}, "jet.peak_cm_s"),
        ({"block": {"jet": {"vessel": "left_ventricle"}}}, "jet.vessel: 'left_ventricle'"),
        ({"block": {"speeds": {"left_ventricle": SPEED}}}, "speeds: .*left_ventricle"),
        ({"volume": {"partitions": 7}}, "must be even"),
        ({"volume": {"readout_stride": 0}}, "readout_stride"),
        ({"volume": {"readout_stride": 500}}, "volume.readout_stride: 500 is above the"),
        (
            {"block": {"jet": {"vessel": "aorta", "centre_mm": 500}}},
            "jet.centre_mm: 500 mm is outs",
        ),
        ({"anatomy": "knee"}, "no named vessels"),
    ],
)
def test_what_a_slab_does_not_read_is_refused_by_name(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _config(**kwargs)


def test_a_played_slab_reads_the_amplitude_and_a_jet_has_a_place():
    config = _config(volume={"imaging": "engine"}, protocol={"min_amplitude": 0.01})
    assert config.protocols["pc"].min_amplitude == 0.01
    jet = {"vessel": "aorta", "centre_mm": 4.0, "length_mm": 12.0}
    assert _config({"jet": jet}).phase_contrast.jet.length_mm == 12.0
