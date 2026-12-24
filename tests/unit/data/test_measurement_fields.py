"""``require_measurement`` and the ``Measurement`` record (SPEC-LIFECYCLE-001 U9, lane F D5).

The characterization of what ``keep_measurement: validation`` emits and of the acquired-input
copy, the shape of ``Measurement``, and the behaviour of ``require_measurement``.
"""

import dataclasses
import re
import typing

import pytest
import torch

from spectramr.config.schemas.data.coils import CoilsConfigSchema
from spectramr.core.coil_map_names import COIL_MAP_ALIASES
from spectramr.data.measurement_fields import (
    MEASUREMENT_KEYS,
    MEASUREMENT_KNOB,
    Measurement,
    MeasurementContext,
    measurement_grid,
    require_measurement,
)
from spectramr.data.plane.project.kept_measurement import KeptMeasurementCheck

INDEX = "/tmp/synth/inference_index.json"


def _batch() -> dict[str, torch.Tensor]:
    y = torch.randn(1, 4, 8, 8, dtype=torch.complex64)
    mask = torch.ones(1, 1, 8, 8)
    maps = torch.randn(1, 4, 8, 8, dtype=torch.complex64)
    return {
        "measured_kspace": y,
        "mask": mask,
        "sensitivity_complex": maps,
        "measurement_grid": torch.tensor([[8, 8]]),
    }


# --- characterization (green, written first, run against the unchanged code) ---------------


def test_keep_measurement_has_three_values():
    # Rewritten on purpose: the prospective-scan branch adds `acquired` (the inference copy's value).
    annotation = CoilsConfigSchema.model_fields["keep_measurement"].annotation
    assert typing.get_args(annotation) == ("off", "validation", "acquired")


def test_a_yaml_cannot_declare_the_acquired_value():
    with pytest.raises(ValueError, match="input_sampling: acquired"):
        CoilsConfigSchema(processing_mode="rss_image", keep_measurement="acquired")


def test_the_kept_measurement_keys_are_the_ones_the_transform_stamps():
    assert MEASUREMENT_KEYS == (
        "measured_kspace",
        "mask",
        "sensitivity_complex",
        "measurement_grid",
    )
    assert KeptMeasurementCheck().applied_record()["keys"] == ", ".join(MEASUREMENT_KEYS)


def test_the_complex_maps_are_not_a_resolve_coil_maps_alias():
    """Why the maps are read under ``sensitivity_complex``: the resolver would miss them, and
    its ``sensitivity`` alias is the magnitude the ESPIRiT transform writes beside them."""
    assert "sensitivity_complex" not in COIL_MAP_ALIASES
    assert "sensitivity" in COIL_MAP_ALIASES


def test_the_transform_refuses_a_subject_without_maps_naming_the_knob():
    import spectramr.data.plane as tio

    subject = tio.Subject(
        measured_kspace=tio.ScalarImage(tensor=torch.zeros(2, 8, 8, 1)),
        mask=tio.LabelMap(tensor=torch.ones(1, 8, 8, 1)),
    )
    subject["measurement_grid"] = torch.tensor([8, 8])
    with pytest.raises(ValueError, match=re.escape("lacks ['sensitivity_complex']")):
        KeptMeasurementCheck()(subject)


@pytest.fixture(scope="module")
def arm():
    from tests.fixtures.self_supervised_batches import load_arm

    return load_arm("ei_multicoil_m4raw_r4")


def _inference_copy_input(arm, sampling: str):
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema
    from spectramr.config.schemas.data import DataModesSchema, ModeConfigSchema

    coils = arm.data.coils.model_copy(update={"keep_measurement": "validation"})
    modes = DataModesSchema(infer=ModeConfigSchema(input_sampling=sampling))
    data = arm.data.model_copy(update={"coils": coils, "modes": modes})
    return arm.model_copy(
        update={"data": data, "undersampling": AccelerationConfigSchema(base_acceleration=4.0)}
    )


def test_an_acquired_input_keeps_the_file_as_its_measurement(arm):
    """Was the ruling-6d.4 refusal; the user funded the prospective-scan branch (new behaviour)."""
    from spectramr.infrastructure.builders.directors.infer_split import config_for_inference

    copy = config_for_inference(_inference_copy_input(arm, "acquired"), INDEX)
    assert copy.data.coils.keep_measurement == "acquired"
    assert copy.undersampling.base_acceleration == 1.0


def test_a_retrospective_input_keeps_the_measurement(arm):
    from spectramr.infrastructure.builders.directors.infer_split import config_for_inference

    copy = config_for_inference(_inference_copy_input(arm, "retrospective"), INDEX)
    assert copy.data.coils.keep_measurement == "validation"


# --- declarations (green) -------------------------------------------------------------------


def test_measurement_is_a_frozen_record_of_y_mask_maps():
    assert [f.name for f in dataclasses.fields(Measurement)] == ["y", "mask", "maps"]
    m = Measurement(y=torch.zeros(1), mask=torch.ones(1), maps=torch.zeros(1))
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.y = torch.ones(1)  # type: ignore[misc]
    assert m != Measurement(y=m.y, mask=m.mask, maps=m.maps)  # identity equality, no tensor ==


def test_the_knob_is_the_schema_field():
    assert MEASUREMENT_KNOB == "data.coils.keep_measurement"
    assert "keep_measurement" in CoilsConfigSchema.model_fields


# --- behaviour (U9 implemented: the four plants below were strict xfails) --------------------


@pytest.mark.parametrize(
    "absent", ["measured_kspace", "mask", "sensitivity_complex", "measurement_grid"]
)
def test_an_absent_field_raises_naming_the_knob(absent):
    batch = _batch()
    del batch[absent]
    with pytest.raises(ValueError, match=re.escape("data.coils.keep_measurement")) as caught:
        require_measurement(batch, "infer")
    assert absent in str(caught.value)


def test_a_none_field_counts_as_absent():
    batch = {**_batch(), "sensitivity_complex": None}
    with pytest.raises(ValueError, match="sensitivity_complex"):
        require_measurement(batch, "calibration")


def test_present_fields_round_trip_unchanged():
    batch = _batch()
    m = require_measurement(batch, "infer")
    assert m.y is batch["measured_kspace"]
    assert m.mask is batch["mask"]
    assert m.maps is batch["sensitivity_complex"]


def test_the_magnitude_alias_is_never_taken_for_the_maps():
    """A batch with only the magnitude ``sensitivity`` has no complex maps: it raises."""
    batch = _batch()
    batch["sensitivity"] = batch.pop("sensitivity_complex").abs()
    with pytest.raises(ValueError, match="sensitivity_complex"):
        require_measurement(batch, "infer")


def test_a_training_batch_yields_the_complex_maps_not_its_bound_magnitude():
    """On ``BatchAdapter.from_dict`` the magnitude ``sensitivity`` binds to ``coil_maps``."""
    from spectramr.data.batch_types import BatchAdapter

    raw = _batch()
    magnitude = raw["sensitivity_complex"].abs()
    batch = BatchAdapter.from_dict(
        {**raw, "sensitivity": magnitude, "input": torch.zeros(1), "target": torch.zeros(1)}
    )
    assert batch.coil_maps is magnitude
    m = require_measurement(batch, "validation")
    assert m.maps is raw["sensitivity_complex"]
    assert m.y is raw["measured_kspace"] and m.mask is raw["mask"]


def test_every_absent_field_is_named_at_once():
    with pytest.raises(ValueError) as caught:
        require_measurement({"mask": torch.ones(1)}, "infer")
    for key in ("measured_kspace", "sensitivity_complex", "measurement_grid"):
        assert key in str(caught.value)


def test_a_non_tensor_field_counts_as_absent():
    batch = {**_batch(), "mask": [1, 0, 1]}
    with pytest.raises(ValueError, match="'mask'"):
        require_measurement(batch, "infer")


def test_a_torchio_image_dict_is_unwrapped():
    batch = _batch()
    y = batch["measured_kspace"]
    batch["measured_kspace"] = {"data": y}
    assert require_measurement(batch, "infer").y is y


def test_an_unknown_context_raises():
    with pytest.raises(ValueError, match="'predict'"):
        require_measurement(_batch(), "predict")  # type: ignore[arg-type]


def test_the_contexts_are_infer_calibration_validation():
    assert typing.get_args(MeasurementContext) == ("infer", "calibration", "validation")


def test_measurement_grid_is_none_without_the_kept_measurement():
    batch = _batch()
    assert measurement_grid(batch) is batch["measurement_grid"]
    del batch["measurement_grid"]
    assert measurement_grid(batch) is None
