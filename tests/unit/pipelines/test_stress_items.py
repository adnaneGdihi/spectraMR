"""The items of every kind are stressed against the target their network was trained for."""

from pathlib import Path

import pytest

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.stress_test import StressSpecSchema
from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.scanner_twin_options import scanner_twin_defects
from spectramr.pipelines.stress_contract import StressRefusedError, derived_block
from spectramr.pipelines.stress_items import unread_of

ARMS = Path("experiments/inprogress/scanner_twin")
SPEC = StressSpecSchema.model_validate({"axes": {"a": {"b": {}}}, "heldout_patients": 2})
NOISE = {"scanner": {"snr0": {"brain": 4.0}}}
DELAY = {"scanner": {"errors": {"gradient_delay_us": [4.0, -3.0, 0.0]}}}
MOTION = {"scanner": {"errors": {"motion": {"kind": "step", "translation_mm": 3.0}}}}


def _arm(name):
    return TrainingSettings.from_yaml(str(ARMS / f"scanner_twin_{name}.yaml"))


def _twin(arm, change):
    data = DataConfigSchema.model_validate(derived_block(arm, SPEC, change))
    assert not scanner_twin_defects(data)
    return data.scanner_twin


@pytest.mark.parametrize(
    "name", ["cest_recon", "mt_ratio", "bold_motion_correction", "bold_distortion_correction"]
)
def test_the_target_stays_what_the_arm_trained_for(name):
    arm = _arm(name)
    trained = arm.data.scanner_twin
    for change in ({}, NOISE):
        twin = _twin(arm, change)
        assert (twin.item, set(twin.corrects)) == (trained.item, set(trained.corrects))
        assert twin.hidden_lesions == "refuse"
    assert set(_twin(arm, DELAY).corrects) == {*trained.corrects, "gradient_delay"}


def test_an_error_the_target_kept_in_training_stays_in_it():
    arm = _arm("bold_motion_correction")
    worse = {"scanner": {"b0_hz_max": 60.0}}
    assert _twin(arm, worse).corrects == ["motion", "b0"]  # its scanner had no field error
    twin = arm.data.scanner_twin
    row = twin.scanners["nominal"].model_copy(update={"b0_hz_max": 30.0})
    twin = twin.model_copy(update={"scanners": {"nominal": row}})
    arm = arm.model_copy(update={"data": arm.data.model_copy(update={"scanner_twin": twin})})
    assert _twin(arm, worse).corrects == ["motion"]


@pytest.mark.parametrize("name", ["phase_contrast_recon", "phase_contrast_velocity"])
def test_a_flow_network_keeps_its_encoding(name):
    arm = _arm(name)
    data = DataConfigSchema.model_validate(derived_block(arm, SPEC, DELAY))
    assert not scanner_twin_defects(data)
    assert data.scanner_twin.corrects is None
    assert data.phase_contrast.venc == arm.data.phase_contrast.venc


def test_blood_that_moves_with_the_patient_is_a_condition_of_a_flow_arm():
    twin = _twin(_arm("phase_contrast_recon"), MOTION)
    moved = [s.errors.motion for s in twin.scanners.values()]
    assert moved and all(m.kind == "step" and m.translation_mm == 3.0 for m in moved)


@pytest.mark.parametrize("name", ["cest_recon", "bold_motion_correction"])
def test_a_level_without_a_meaning_for_the_kind_is_refused_by_name(name):
    with pytest.raises(ValueError, match=r"errors\.motion"):
        _twin(_arm(name), MOTION)


def test_a_condition_with_nothing_left_to_correct_is_refused():
    arm = _arm("mt_ratio")
    twin = arm.data.scanner_twin.model_copy(update={"corrects": ["eddy"]})
    bad = arm.model_copy(update={"data": arm.data.model_copy(update={"scanner_twin": twin})})
    with pytest.raises(ValueError, match="its input would be its target"):
        derived_block(bad, SPEC, {})


@pytest.mark.parametrize("name", ["course", "volume_unet3d", "maps_stack"])
def test_a_kind_that_is_not_scored_is_refused_by_name(name):
    arm = _arm(name)
    item = arm.data.scanner_twin.item
    with pytest.raises(StressRefusedError, match=rf"'{item}'.*saturation"):
        derived_block(arm, SPEC, {})


@pytest.mark.parametrize(
    ("change", "unread"),
    [
        ({"scanner": {"snr0": {"abdomen": 9.0}}}, ["scanner.snr0.abdomen"]),
        ({"scanner": {"snr0": {"abdomen": 9.0, "brain": 9.0}}}, []),
        ({"scanner": {"snr0": {"abdomen": 9.0}, "field_t": 0.3}}, ["scanner.snr0.abdomen"]),
        ({"scanner": {"errors": {"draw": {"scales": {"knee": {"delay": 2.0}}}}}},
         ["scanner.errors.draw.scales.knee"]),
        ({"scanner": {"errors": {"gradient_delay_us": [1, 0, 0]}, "artefacts": {"emi": 1.0}}}, []),
        ({"protocols": {"flair": {"te_ms": 90}}}, ["protocols.flair"]),
        ({"protocols": {"flair": {"te_ms": 90}, "t1w": {"te_ms": 20}}}, []),
        ({}, []),
    ],
)  # fmt: skip
def test_the_settings_of_a_level_the_arm_never_reads_are_named(change, unread):
    assert unread_of(change, {"brain"}, {"t1w"}) == unread
