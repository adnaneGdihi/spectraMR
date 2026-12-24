"""A declared ``resize`` entry: served by the plane's ``Resize``, every other shape refused by name."""

from __future__ import annotations

import pytest

from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.registry import get_transform
from spectramr.data.plane import Resize
from spectramr.data.plane_spec.spec import build_plane_spec
from spectramr.data.plane_spec.validate import validate_plane_spec
from tests.unit.data.plane_spec._settings import make_settings


def _chain(entry, dataset_type="nifti"):
    config = TransformChainConfig(
        patch_size=(8, 8, 1),
        acceleration=1,
        dataset_type=dataset_type,
        extra_transforms=[("resize", entry)],
    )
    return build_transform_chain(config, "val")


def test_it_is_registered_and_builds_a_plane_resize_in_both_chains() -> None:
    assert get_transform("resize").cls is Resize
    config = TransformChainConfig(
        patch_size=(8, 8, 1),
        acceleration=1,
        dataset_type="nifti",
        extra_transforms=[("resize", {"target_shape": [16, 16, 1]})],
    )
    for role in ("train", "val"):
        names = [
            type(t).__name__ for t in build_transform_chain(config, role).transforms
        ]
        assert names.count("Resize") == 1


def test_the_plan_check_serves_a_declared_resize() -> None:
    pytest.importorskip("spectramr_io")
    entry = {"name": "resize", "kwargs": {"target_shape": [16, 16, 1]}}
    settings = make_settings(data__dataset_type="nifti", data__processing__transforms=[entry])
    validate_plane_spec(build_plane_spec(settings))


@pytest.mark.parametrize(
    ("entry", "kw", "refusal"),
    [
        ({}, {}, "missing_target_shape"),
        ({"target_shape": 2.5}, {}, "bad_target_shape_type"),
        ({"target_shape": [8, 8]}, {}, "bad_target_shape_type"),
        ({"target_shape": [8, 0, 1]}, {}, "nonpositive_target_extent"),
        ({"target_shape": [8, 8, 1], "p": 0.5}, {}, "unsupported_option"),
        ({"target_shape": [8, 8, 1], "image_interpolation": "cubic"}, {}, "unknown_interpolation"),
        ({"target_shape": [8, 8, 1]}, {"dataset_type": "kspace"}, "complex_kspace_input"),
    ],
)
def test_each_unserved_shape_is_refused_by_name(entry, kw, refusal) -> None:
    with pytest.raises(ValueError, match=refusal):
        _chain(entry, **kw)


def test_declaring_it_twice_is_refused() -> None:
    config = TransformChainConfig(
        patch_size=(8, 8, 1),
        acceleration=1,
        dataset_type="nifti",
        extra_transforms=[("resize", {"target_shape": [8, 8, 1]})] * 2,
    )
    with pytest.raises(ValueError, match="declared_twice"):
        build_transform_chain(config, "val")
