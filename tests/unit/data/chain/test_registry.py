"""The declared-transform registry is filled by the plane classes, with the table the owner registered.

Proof of three claims: the table is unchanged by the move, every name builds through the director
to its plane class, and the registry fills on a cold import without any module of the doomed set.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any
from unittest import mock

import pytest

from spectramr.data.chain.registry import (
    TRANSFORM_REGISTRY,
    RegisteredTransform,
    get_transform,
    list_transforms,
    register_transform,
)
from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.infrastructure.builders.directors.build_preflight import preflight_plane
from spectramr.infrastructure.builders.directors.data_pipeline_director import DataPipelineDirector
from tests.architecture._doomed_imports import DOOMED
from tests.unit.data.plane_spec._settings import make_settings

pytestmark = pytest.mark.unit


def row(cls, randomness, placement, produces, requires, modifies):
    return (cls, randomness, placement, produces, requires, modifies)


#: name -> (class, randomness, placement, produces, requires, modifies), recorded from the owner
#: registrations (``spectramr.data.transforms``) before they moved onto the plane classes.
OWNER_TABLE = {
    "coil_dropout": row(
        "CoilDropout",
        "train_only",
        "coil_select",
        ("coil_keep",),
        ("input",),
        ("input", "target", "kspace", "sensitivity_complex", "sensitivity", "noise_covariance"),
    ),
    "coil_subset": row(
        "CoilSubset",
        "none",
        "coil_select",
        ("coil_keep", "target_full_coil"),
        ("input",),
        ("input", "target", "kspace", "sensitivity_complex", "sensitivity", "noise_covariance"),
    ),
    "coil_whitening": row(
        "CoilWhitening",
        "none",
        "coil_whiten",
        ("coil_whitening_record", "coil_unwhitener"),
        ("input",),
        ("input", "target", "kspace", "sensitivity_complex", "sensitivity", "noise_covariance"),
    ),
    "complementary_rep_masking": row(
        "ComplementaryRepMasking",
        "per_sample_seeded",
        "declared",
        ("mask", "loss_mask", "measured_kspace"),
        ("input", "file_id"),
        (),
    ),
    "espirit_sensitivity": row(
        "ESPIRiTSensitivityTransform",
        "none",
        "declared",
        ("sensitivity", "sensitivity_complex"),
        (),
        (),
    ),
    "foreground_mask": row(
        "ForegroundMaskExtractor", "none", "declared", ("foreground_mask",), ("input",), ()
    ),
    "graph_encoding": row(
        "GraphEncodingTransform",
        "per_sample_seeded",
        "encode",
        ("graph_nodes", "graph_h", "graph_w", "graph_k_neighbors"),
        ("kspace",),
        (),
    ),
    "hardware_unwarp": row(
        "HardwareUnwarp", "none", "declared", ("hardware_warp_displacement",), ("input",), ()
    ),
    "homomorphic_bias_correction": row(
        "HomomorphicBiasFieldCorrection", "none", "declared", ("input_log_bias",), ("input",), ()
    ),
    "homomorphic_bias_field": row(
        "HomomorphicBiasFieldDecomposition",
        "none",
        "declared",
        ("log_anatomy", "log_bias"),
        ("input",),
        (),
    ),
    "joint_rotation": row(
        "JointKSpaceImageRotation",
        "train_only",
        "declared",
        (),
        ("input",),
        ("input", "target", "mri"),
    ),
    "mrf_spiral_trajectory_sim": row(
        "MRFSpiralTrajectorySimulation", "none", "declared", (), ("input",), ("input",)
    ),
    "operator_consistent_augmentation": row(
        "OperatorConsistentAugmentation",
        "train_only",
        "head_augmentation",
        ("operator_consistent_augmentation_record",),
        ("sensitivity_complex",),
        ("sensitivity_complex", "sensitivity", "kspace"),
    ),
    "phase_residual": row(
        "PhaseResidualTransform", "none", "declared", ("phase_residual",), ("input",), ()
    ),
    "resolution_degradation": row(
        "ResolutionDegradation",
        "train_only",
        "declared",
        ("resolution_degradation_record",),
        ("input",),
        ("input",),
    ),
    "scout_acquisition": row(
        "ScoutAcquisitionTransform", "none", "declared", ("scout",), ("input",), ()
    ),
    "select_middle_slice": row(
        "SelectMiddleSlice", "none", "declared", (), ("input",), ("target",)
    ),
    "sim2rank_degradation": row(
        "Sim2RankDegradationTransform",
        "per_sample_seeded",
        "augmentation",
        (),
        ("input",),
        ("input",),
    ),
    "simulate_ulf_from_qmaps": row(
        "SimulateULFFromQMaps",
        "per_sample_seeded",
        "declared",
        ("input", "target"),
        ("t1", "t2", "pd"),
        (),
    ),
    "slab_to_channel": row(
        "SlabToChannel", "none", "declared", (), ("input",), ("input", "target")
    ),
    "slice_profile": row(
        "SliceProfileTransform",
        "none",
        "declared",
        ("slice_profile_ratio", "slice_profile_z_axis"),
        ("input",),
        ("input", "target"),
    ),
    "svd_coil_compression": row(
        "SVDCoilCompressionOnInput", "none", "declared", ("coil_compression",), (), ()
    ),
    "synthetic_lesion": row(
        "SyntheticLesionTransform", "train_only", "declared", (), ("input",), ("input", "target")
    ),
    "synthetic_marker": row(
        "SyntheticMarkerTransform", "per_sample_seeded", "declared", ("marker",), ("input",), ()
    ),
}

#: Registrants the plane added; the owner never had them.
PLANE_ONLY = {
    "canonical_orientation": row(
        "CanonicalOrientation", "none", "head_augmentation", (), ("input",), ("input", "target")
    ),
    "brain_extraction": row(
        "BrainExtraction", "none", "head_augmentation", ("brain_mask",), ("input",),
        ("input", "target"),
    ),
    "deface": row(
        "Deface", "none", "head_augmentation", (), ("input",),
        ("input", "target"),
    ),
    "diffusion_motion_correction": row(
        "DiffusionMotionCorrection", "none", "head_augmentation", (), ("input", "b_values", "b_vectors"),
        ("input", "target", "b_vectors"),
    ),
    "gibbs_unringing": row(
        "GibbsUnringing", "none", "head_augmentation", (), ("input",),
        ("input", "target"),
    ),
    "n4_bias_correction": row(
        "N4BiasFieldCorrection", "none", "head_augmentation", (), ("input",),
        ("input", "target"),
    ),
    "normalise_to_template": row(
        "NormaliseToTemplate", "none", "head_augmentation", (), ("input",),
        ("input", "target"),
    ),
    "register_to_reference": row(
        "RegisterToReference", "none", "head_augmentation", (), ("input", "target"), ("input",)
    ),
    "resize": row("Resize", "none", "geometry", (), ("input",), ("input", "target")),
    "series_motion_correction": row(
        "SeriesMotionCorrection", "none", "head_augmentation", ("motion_parameters", "motion_covered"), ("input",),
        ("input", "target"),
    ),
    "slice_timing_correction": row(
        "SliceTimingCorrection", "none", "head_augmentation", (), ("input",),
        ("input", "target"),
    ),
    "spatial_smoothing": row(
        "SpatialSmoothing", "none", "head_augmentation", (), ("input",),
        ("input", "target"),
    ),
    "susceptibility_unwarp": row(
        "SusceptibilityUnwarp", "none", "head_augmentation", ("susceptibility_field",), ("input", "target"),
        ("input", "target"),
    ),
    "target_scanner": row(
        "TargetScanner", "per_sample_seeded", "declared", (), ("target", "file_id"), ("input",)
    ),
}

#: Declared kwargs a name needs to build; the rest take none.
DECLARED_KWARGS = {
    "graph_encoding": {"k_neighbors": 8, "max_nodes": 64},
    "operator_consistent_augmentation": {"groups": ["flip_pe"], "sigma": 5.0, "pe_axis": "W"},
    "resolution_degradation": {"fractions": [0.5]},
    "simulate_ulf_from_qmaps": {"b0_source": 3.0},
    "sim2rank_degradation": {"axis": "rician", "theta": 0.5},
}
#: Names the plane spec refuses on the option it carries, after the chain step is built.
REFUSED_BY_THE_SPEC = {"hardware_unwarp", "joint_rotation", "resolution_degradation"}
#: Names a ``data.coils`` / ``mrf`` block mounts, never ``data.processing.transforms``.
MOUNTED_BY_A_BLOCK = {"coil_dropout", "coil_subset", "coil_whitening", "mrf_spiral_trajectory_sim"}


def test_the_registry_table_equals_the_owner_table() -> None:
    table = {**OWNER_TABLE, **PLANE_ONLY}
    assert set(list_transforms()) == set(table)
    for name, (cls, randomness, placement, produces, requires, modifies) in table.items():
        entry = get_transform(name)
        assert (entry.cls.__name__, entry.randomness, entry.placement.value) == (
            cls,
            randomness,
            placement,
        ), name
        assert (entry.produces, entry.requires, entry.modifies) == (produces, requires, modifies)


def test_every_registrant_is_a_plane_class() -> None:
    for name, entry in TRANSFORM_REGISTRY.items():
        assert entry.cls.__module__.startswith("spectramr.data.plane."), name


def test_owner_refusal_is_gone() -> None:
    assert "owner_refusal" not in RegisteredTransform.__dataclass_fields__
    removed: dict[str, Any] = {"owner_refusal": "no"}
    with pytest.raises(TypeError):
        register_transform("_x", randomness="none", placement="declared", **removed)


def _plane_chain(refused: bool, **edits):
    """The director's chain steps; ``refused`` expects the spec to refuse after the chain was built."""
    pool = [{"subject_id": f"s{i}", "primary_path": f"s{i}.h5"} for i in range(6)]
    index = mock.MagicMock(train=pool[:4], val=pool[4:], test=[], partition={})
    director = DataPipelineDirector(make_settings(data__dataset_type="kspace", **edits))
    with mock.patch.object(ManifestLoader, "load_index", return_value=index):
        if refused:
            with pytest.raises(PlaneRefused, match="plane refused stage:"):
                preflight_plane(director)
        else:
            preflight_plane(director)
    return {
        role: [t for step in steps for t in step.transforms]
        for role, steps in director.chain_steps.items()
    }


@pytest.mark.parametrize("name", sorted(set(OWNER_TABLE) - MOUNTED_BY_A_BLOCK))
def test_a_declared_name_builds_its_plane_class_through_the_director(name) -> None:
    kwargs = DECLARED_KWARGS.get(name, {})
    edits = {}
    if name == "hardware_unwarp":
        from tests.unit.data.transforms.test_registry import _identity_hardware_warp_artifact

        kwargs = {"artifact_path": _identity_hardware_warp_artifact()}
    if name == "sim2rank_degradation":
        edits["data__acquisition__phase_encode_axis"] = -2
        edits["data__acquisition__acquired_pe_lines"] = "measured"
    declared = [{"name": name, "kwargs": kwargs}]
    chains = _plane_chain(
        name in REFUSED_BY_THE_SPEC, data__processing__transforms=declared, **edits
    )
    cls = TRANSFORM_REGISTRY[name].cls
    roles = ["train"] if TRANSFORM_REGISTRY[name].randomness == "train_only" else ["train", "val"]
    for role in roles:
        assert any(type(t) is cls for t in chains[role]), (name, role)


def test_the_registry_fills_on_a_cold_import_without_the_doomed_set() -> None:
    code = (
        "import json, sys\n"
        "import spectramr.data.chain.registry as r\n"
        "names = r.list_transforms()\n"
        "hit = sorted(m for m in sys.modules if any(m == d or m.startswith(d + '.') "
        "for d in json.loads(sys.argv[1])))\n"
        "print(json.dumps([len(names), hit]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, json.dumps(list(DOOMED))],
        capture_output=True,
        text=True,
        check=True,
    )
    count, doomed = json.loads(out.stdout.strip().splitlines()[-1])
    assert count == len(OWNER_TABLE) + len(PLANE_ONLY)
    assert doomed == []
