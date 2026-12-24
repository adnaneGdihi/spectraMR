"""The randomness contract of the transform registry.

Registry transforms are appended to the train AND validation chains. A stochastic
one drawing from the global RNG made the validation input differ on every pass, so
every registered transform now declares ``randomness``; ``train_only`` entries are
dropped from validation and ``per_sample_seeded`` ones draw from (file_id, slice).
"""

from __future__ import annotations

import copy

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.registry import TRANSFORM_REGISTRY, register_transform

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("plane_draws")]

_KINDS = ("none", "train_only", "per_sample_seeded")


def _names(compose: tio.Compose) -> list[str]:
    return [type(t).__name__ for t in compose.transforms]


def _subject(file_id: str = "vol_a") -> tio.Subject:
    g = torch.Generator().manual_seed(0)
    img = torch.rand(1, 8, 8, 5, generator=g)
    return tio.Subject(
        input=tio.ScalarImage(tensor=img.clone()),
        target=tio.ScalarImage(tensor=img.clone()),
        kspace=tio.ScalarImage(tensor=torch.rand(2, 8, 8, 5, generator=g)),
        file_id=file_id,
        slice_index=3,
    )


def test_every_registered_transform_declares_randomness() -> None:
    undeclared = {
        name: getattr(entry, "randomness", None)
        for name, entry in TRANSFORM_REGISTRY.items()
        if getattr(entry, "randomness", None) not in _KINDS
    }
    assert not undeclared, f"registered transforms without a randomness kind: {undeclared}"


@pytest.mark.parametrize(
    "name, kind",
    [
        ("synthetic_marker", "per_sample_seeded"),
        ("graph_encoding", "per_sample_seeded"),
        ("simulate_ulf_from_qmaps", "per_sample_seeded"),
        ("complementary_rep_masking", "per_sample_seeded"),
        ("joint_rotation", "train_only"),
    ],
)
def test_the_stochastic_transforms_are_classified(name: str, kind: str) -> None:
    assert getattr(TRANSFORM_REGISTRY[name], "randomness", None) == kind


def test_registering_without_a_randomness_declaration_raises() -> None:
    """Planted: a new stochastic transform cannot slip in undeclared."""

    class _Planted(tio.Transform):
        def apply_transform(self, subject):
            return subject

    try:
        with pytest.raises(TypeError, match="randomness"):
            register_transform(
                "_planted_undeclared", placement="declared", produces=("x",)
            )(_Planted)
    finally:
        TRANSFORM_REGISTRY.pop("_planted_undeclared", None)


def test_registering_an_unknown_randomness_kind_raises() -> None:
    try:
        with pytest.raises(ValueError, match="randomness"):
            register_transform(
                "_planted_kind", randomness="sometimes", placement="declared", produces=("x",)
            )
    finally:
        TRANSFORM_REGISTRY.pop("_planted_kind", None)


def test_train_only_absent_from_val() -> None:
    config = TransformChainConfig(extra_transforms=[("joint_rotation", {})])
    train = build_transform_chain(config, "train")
    val = build_transform_chain(config, "val")
    assert "JointKSpaceImageRotation" in _names(train)
    assert "JointKSpaceImageRotation" not in _names(val)


def test_val_chain_is_identical_across_two_passes() -> None:
    config = TransformChainConfig(
        patch_size=(8, 8, 5),
        extra_transforms=[("synthetic_marker", {"num_markers": 2, "run_seed": 0})],
        enable_graph_encoding=True,
        graph_config={"k_neighbors": 4, "max_nodes": 16, "run_seed": 0},  # < 8*8, so the subsample fires
    )
    val = build_transform_chain(config, "val")
    names = _names(val)
    assert {"SyntheticMarkerTransform", "GraphEncodingTransform"} <= set(names)

    subject = _subject()
    first, second = val(copy.deepcopy(subject)), val(copy.deepcopy(subject))
    torch.testing.assert_close(first["marker"].data, second["marker"].data, rtol=0, atol=0)
    torch.testing.assert_close(first["graph_nodes"], second["graph_nodes"], rtol=0, atol=0)
