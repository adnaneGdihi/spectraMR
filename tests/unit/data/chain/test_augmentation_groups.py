"""``data.augmentation.transforms``: named OneOf groups over enabled augmentations."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.data.chain.augmentation_factory import TorchIOAugmentationFactory
from spectramr.infrastructure.training.snapshot_provenance import _flatten_transforms


def _cfg(groups, **flags):
    return AugmentationConfigSchema(enabled=True, transforms=groups, **flags)


def _built(cfg):
    return TorchIOAugmentationFactory.build(cfg, dataset_type="nifti")


def test_a_group_replaces_its_members_with_one_oneof_at_the_first_slot() -> None:
    cfg = _cfg(
        {"photometric": {"members": {"RandomNoise": 1, "RandomBlur": 3}}},
        enable_flip=True,
        enable_noise=True,
        enable_blur=True,
    )
    names = [type(t).__name__ for t in _built(cfg).transforms]
    assert names == ["RandomFlip", "OneOf"]


def test_no_group_leaves_the_chain_as_it_was() -> None:
    names = [
        type(t).__name__ for t in _built(_cfg({}, enable_noise=True, enable_blur=True)).transforms
    ]
    assert names == ["RandomNoise", "RandomBlur"]


def test_the_snapshot_walk_descends_into_the_oneof_and_stamps_its_weights() -> None:
    cfg = _cfg(
        {"g": {"members": {"RandomNoise": 1, "RandomBlur": 3}}}, enable_noise=True, enable_blur=True
    )
    out: list = []
    _flatten_transforms(_built(cfg), out, 0)
    assert [r["name"] for r in out] == ["OneOf", "RandomNoise", "RandomBlur"]
    assert out[0]["probabilities"] == pytest.approx([0.25, 0.75])


@pytest.mark.parametrize(
    "groups",
    [
        {"g": {"members": {"RandomNoise": 1, "Bogus": 1}}},
        {"g": {"members": {"RandomNoise": 1}}},
        {"g": {"members": {"RandomNoise": 1, "RandomBlur": 0}}},
        {"g": {"members": {"RandomNoise": 1, "RandomBlur": 1}, "extra": 1}},
        {
            "a": {"members": {"RandomNoise": 1, "RandomBlur": 1}},
            "b": {"members": {"RandomNoise": 1, "RandomFlip": 1}},
        },
        {"g": {"members": {"RandomNoise": 1, "RandomGamma": 1}}},
    ],
)
def test_an_ill_formed_group_raises_at_load(groups) -> None:
    with pytest.raises(ValidationError):
        _cfg(groups, enable_noise=True, enable_blur=True, enable_flip=True)
