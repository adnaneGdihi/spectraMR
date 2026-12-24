"""Each plane stage and its torchio twin bind one shared ``applied_record`` (one owner, no drift)."""

from __future__ import annotations

import importlib

import pytest

from spectramr.core.seed_streams import SeedStream
from spectramr.data.plane.project import Sim2RankDegradationTransform
from spectramr.data.stage_common import stage_records

#: (twin module, twin class, plane module, plane class, shared record)
PAIRS = [
    ("acquired_measurement", "AcquiredMeasurement", "acquired_measurement_record"),
    ("coil_subset", "CoilDropout", "coil_dropout_record"),
    ("coil_subset", "CoilSubset", "coil_subset_record"),
    ("coil_whitening", "CoilWhitening", "coil_whitening_record"),
    ("espirit_sensitivity", "ESPIRiTSensitivityTransform", "espirit_record"),
    ("kept_measurement", "KeptMeasurementCheck", "kept_measurement_record"),
    ("physics_sync", "PhysicsSynchronization", "physics_sync_record"),
    ("tio_physics", "PhysicsInformedMasking", "masking_record"),
    ("digital_twin_degradation", "DigitalTwinDegradation", "digital_twin_record"),
    ("sim2rank_degradation", "Sim2RankDegradationTransform", "sim2rank_record"),
    ("operator_consistent_augmentation", "OperatorConsistentAugmentation", "operator_consistent_record"),
]  # fmt: skip


@pytest.mark.parametrize(("plane_mod", "plane_cls", "record"), PAIRS)
def test_the_plane_class_binds_the_shared_record(plane_mod: str, plane_cls: str, record: str) -> None:
    plane = getattr(importlib.import_module(f"spectramr.data.plane.project.{plane_mod}"), plane_cls)
    assert plane.applied_record is getattr(stage_records, record)


def test_physics_sync_record_states_the_kspace_definition() -> None:
    class _Stage:
        source_key, kspace_key = "input", "kspace"

    assert stage_records.physics_sync_record(_Stage()) == {
        "kspace_definition": "fft2c(input)/interleaved",
        "source_key": "input",
        "kspace_key": "kspace",
    }


def test_the_seed_record_names_the_seed_plan_stream() -> None:
    assert stage_records.seed_record(7) == {
        "seed_stream": SeedStream.DATA_SAMPLE.value,
        "run_seed": 7,
    }


def test_sim2rank_seeding_is_not_an_option() -> None:
    with pytest.raises(TypeError, match="seeding"):
        Sim2RankDegradationTransform(
            axis="gibbs", theta=0.5, phase_encode_axis=-1, seeding="per_pass"
        )
