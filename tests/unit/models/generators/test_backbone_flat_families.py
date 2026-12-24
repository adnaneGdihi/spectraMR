"""Which backbone families still take flat ``model_kwargs``; the last step-2 PR empties it."""

from __future__ import annotations

from spectramr.config.schemas.child_node import MIGRATED_BACKBONES
from spectramr.models.generators.backbone_builders import (
    BACKBONE_PARAMS,
    backbone_params_model,
    registered_backbone_names,
)

#: Updated by each family PR: its names leave this list and join ``MIGRATED_BACKBONES``.
FLAT_FAMILIES: tuple[str, ...] = ()


def test_the_flat_families_are_exactly_the_unmigrated_registered_backbones() -> None:
    flat = tuple(sorted(set(registered_backbone_names()) - MIGRATED_BACKBONES))
    assert flat == FLAT_FAMILIES


def test_a_backbone_is_migrated_exactly_when_it_has_a_params_model() -> None:
    assert set(BACKBONE_PARAMS) == set(MIGRATED_BACKBONES)
    assert all(backbone_params_model(n) is not None for n in MIGRATED_BACKBONES)
