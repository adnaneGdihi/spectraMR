"""Placement is required and closed, on a registration and on a table row (planted violations)."""

from __future__ import annotations

import pytest

from spectramr.data import plane as tio
from spectramr.data.chain import chain_layout_steps
from spectramr.data.chain.registry import TRANSFORM_REGISTRY, register_transform
from spectramr.data.chain.stages import (
    StagePlacement,
    TransformStage,
    placement_index,
    resolve_placement,
)


class _Planted(tio.Transform):
    def apply_transform(self, subject):
        return subject


def test_registering_without_a_placement_raises() -> None:
    try:
        with pytest.raises(TypeError, match="placement"):
            register_transform("_planted_unplaced", randomness="none", produces=("x",))(_Planted)
    finally:
        TRANSFORM_REGISTRY.pop("_planted_unplaced", None)
    assert "_planted_unplaced" not in TRANSFORM_REGISTRY


def test_registering_an_unknown_placement_raises_listing_the_valid_ones() -> None:
    try:
        with pytest.raises(ValueError, match=r"placement='tail'.*'declared'"):
            register_transform(
                "_planted_misplaced", randomness="none", placement="tail", produces=("x",)
            )
    finally:
        TRANSFORM_REGISTRY.pop("_planted_misplaced", None)


def test_a_stage_with_an_unknown_placement_raises() -> None:
    with pytest.raises(ValueError, match=r"stage '_planted'.*placement='late'.*'sync'"):
        TransformStage("_planted", "late", chain_layout_steps._append_subject_sync)


def test_a_stage_with_an_unknown_role_raises() -> None:
    with pytest.raises(ValueError, match="unknown roles"):
        TransformStage(
            "_planted",
            StagePlacement.SYNC,
            chain_layout_steps._append_subject_sync,
            roles=frozenset({"test"}),
        )
    with pytest.raises(ValueError, match="unknown roles"):
        TransformStage(
            "_planted",
            StagePlacement.SYNC,
            chain_layout_steps._append_subject_sync,
            role_kwargs={"test": {}},
        )


def test_a_placement_string_resolves_to_its_member() -> None:
    assert resolve_placement("geometry", owner="x") is StagePlacement.GEOMETRY


def test_order_is_declaration_order_not_alphabetical() -> None:
    assert placement_index(StagePlacement.METADATA) == 0
    assert placement_index(StagePlacement.SYNC) == len(StagePlacement) - 1
    assert placement_index(StagePlacement.MASK) < placement_index(StagePlacement.DECLARED)
