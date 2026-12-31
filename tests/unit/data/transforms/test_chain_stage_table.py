"""The stage table builds the chains the two hand-written builders built.

The expected chains were recorded from ``build_train_transforms`` and
``build_val_transforms`` before the table replaced them; each config reaches rows the
corpus rarely exercises (multi-echo, graph, coil subset and whitening, the padded-slice
guard, the kept-measurement check).
"""

from __future__ import annotations

import pytest

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.data import plane as tio
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import (
    STAGE_TABLE,
    build_transform_chain,
    resolve_stages,
)
from spectramr.data.chain.registry import TRANSFORM_REGISTRY, register_transform
from spectramr.data.chain.stages import ROLES, StagePlacement, placement_index
from spectramr.data.plane_spec.chain_classes import PLANE
from tests.unit.data.transforms._probe_classes import serve_probes

_MULTI_ECHO_GRAPH = {
    "multi_echo_enabled": True,
    "coil_processing_mode": "flatten",
    "dataset_type": "kspace",
    "normalize_kspace": True,
    "trajectory_type": "cartesian",
    "acceleration": 4.0,
    "center_fraction": 0.08,
    "mask_direction": "y",
    "enable_graph_encoding": True,
    "graph_config": {"k_neighbors": 8, "max_nodes": 64, "run_seed": 0},
    "image_undersampling": True,
    "extra_transforms": [("synthetic_lesion", {})],
}
_SENSE_COILS = {
    "coil_processing_mode": "sense",
    "dataset_type": "m4raw",
    "stamp_acquired_extent": True,
    "coil_dropout_probability": 0.5,
    "coil_eval_keep": (0, 1),
    "coil_whitening_enabled": True,
}
_AUGMENTED = {
    "augmentation_config": AugmentationConfigSchema(enabled=True, enable_flip=True),
    "stamp_acquired_extent": True,
}
_KEPT_MEASUREMENT = {
    "patch_size": (32, 32, 1),
    "trajectory_type": "cartesian",
    "acceleration": 4.0,
    "center_fraction": 0.25,
    "mask_direction": "y",
    "dataset_type": "kspace",
    "coil_processing_mode": "rss_image",
    "keep_measurement": "validation",
}

_HEAD = ["_ResampleToReferenceTransform", "EnsureSpatialConsistency"]
_TAIL = ["EnsureSpatialConsistency", "_SyncSubjectAttributes"]

EXPECTED = {
    ("multi_echo_graph", "train"): [
        "BundleMultiEcho", "_ResampleToReferenceTransform", "EnsureSpatialConsistency",
        "_EnsureMinimumSpatialSize", "ComplexToRealTransform", "KSpaceNormalizationTransform",
        "PhysicsInformedMasking", "GraphEncodingTransform", "EnsureSpatialConsistency",
        "SyntheticLesionTransform", "RetrospectiveImageUndersampling",
        "_SyncSubjectAttributes",
    ],
    ("multi_echo_graph", "val"): [
        "BundleMultiEcho", "_ResampleToReferenceTransform", "EnsureSpatialConsistency",
        "_EnsureMinimumSpatialSize", "ComplexToRealTransform", "KSpaceNormalizationTransform",
        "PhysicsInformedMasking", "GraphEncodingTransform", "_ValDebugStats",
        "EnsureSpatialConsistency", "RetrospectiveImageUndersampling",
        "_SyncSubjectAttributes",
    ],
    ("sense_coils", "train"): [
        "CoilDropout", "CoilWhitening", *_HEAD, "StampAcquiredExtent",
        "_EnsureMinimumSpatialSize", "CoilCombineTransform", "_NoOpTransform", *_TAIL,
    ],
    ("sense_coils", "val"): [
        "CoilSubset", "CoilWhitening", *_HEAD, "StampAcquiredExtent",
        "_EnsureMinimumSpatialSize", "CoilCombineTransform", "_NoOpTransform",
        "_ValDebugStats", *_TAIL,
    ],
    ("augmented", "train"): [
        *_HEAD, "StampAcquiredExtent", "_EnsureMinimumSpatialSize", "Compose[RandomFlip]",
        "RefuseSpatialAugmentationOfPaddedSlice", "PhysicsSynchronization", "_NoOpTransform",
        *_TAIL,
    ],
    ("augmented", "val"): [
        *_HEAD, "StampAcquiredExtent", "_EnsureMinimumSpatialSize", "PhysicsSynchronization",
        "_NoOpTransform", "_ValDebugStats", *_TAIL,
    ],
    ("kept_measurement", "train"): [
        *_HEAD, "_EnsureMinimumSpatialSize", "PhysicsInformedMasking", "CoilCombineTransform",
        *_TAIL,
    ],
    ("kept_measurement", "val"): [
        *_HEAD, "_EnsureMinimumSpatialSize", "PhysicsInformedMasking", "CoilCombineTransform",
        "KeptMeasurementCheck", "_ValDebugStats", *_TAIL,
    ],
}  # fmt: skip

CONFIGS = {
    "multi_echo_graph": _MULTI_ECHO_GRAPH,
    "sense_coils": _SENSE_COILS,
    "augmented": _AUGMENTED,
    "kept_measurement": _KEPT_MEASUREMENT,
}


def _names(chain: tio.Compose) -> list[str]:
    out = []
    for t in chain.transforms:
        members = getattr(t, "transforms", None)
        name = type(t).__name__
        out.append(f"{name}[{','.join(type(m).__name__ for m in members)}]" if members else name)
    return out


@pytest.mark.parametrize(("config", "role"), sorted(EXPECTED))
def test_the_table_builds_the_recorded_chain(config: str, role: str) -> None:
    chain = build_transform_chain(TransformChainConfig(**CONFIGS[config]), role)  # ty: ignore[invalid-argument-type]
    assert _names(chain) == EXPECTED[(config, role)]


def test_rows_are_walked_in_slot_order() -> None:
    for role in ROLES:
        indices = [placement_index(stage.placement) for stage in resolve_stages(role)]
        assert indices == sorted(indices)


def test_an_unknown_role_raises() -> None:
    with pytest.raises(ValueError, match="Unknown transform chain role 'test'"):
        build_transform_chain(TransformChainConfig(), "test")


def test_a_knob_mounted_registration_sits_at_its_owner_row() -> None:
    """The placement of a transform a row mounts itself is the row's slot."""
    for stage in STAGE_TABLE:
        for name in stage.mounts:
            assert TRANSFORM_REGISTRY[name].placement is stage.placement, name


def test_a_declared_transform_mounts_at_its_registered_slot(monkeypatch) -> None:
    """Placement is read: an entry registered at ``geometry`` runs before the coil layout."""

    class _Probe(PLANE.stock.Transform):
        def apply_transform(self, subject):
            return subject

    register_transform(
        "_planted_geometry_probe", randomness="none", placement="geometry", modifies=("input",)
    )(_Probe)
    serve_probes(monkeypatch, _Probe)
    try:
        config = TransformChainConfig(
            dataset_type="m4raw",
            coil_processing_mode="flatten",
            extra_transforms=[("_planted_geometry_probe", {})],
        )
        names = _names(build_transform_chain(config, "val"))
    finally:
        TRANSFORM_REGISTRY.pop("_planted_geometry_probe", None)
    assert names.index("_EnsureMinimumSpatialSize") < names.index("_Probe")
    assert names.index("_Probe") < names.index("ComplexToRealTransform")


def test_the_coil_layout_covers_every_mode_the_schema_accepts() -> None:
    from typing import get_args

    from spectramr.config.schemas.data import CoilsConfigSchema
    from spectramr.data.chain.chain_coil_steps import _COIL_LAYOUT_STEPS

    modes = get_args(CoilsConfigSchema.model_fields["processing_mode"].annotation)
    assert set(modes) <= set(_COIL_LAYOUT_STEPS)


def test_placements_are_the_spec_order() -> None:
    assert [p.value for p in StagePlacement][:6] == [
        "metadata",
        "head_augmentation",
        "coil_compress",
        "coil_select",
        "coil_whiten",
        "geometry",
    ]
    assert list(StagePlacement)[-3:] == [
        StagePlacement.DECLARED,
        StagePlacement.BRIDGE,
        StagePlacement.SYNC,
    ]
