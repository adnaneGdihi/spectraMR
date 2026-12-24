"""The frozen map of flat keys each migrated backbone family moved into its node."""

from __future__ import annotations

from spectramr.config.schemas.backbone_family_moves import FAMILY_MOVES
from spectramr.config.schemas.child_node import MIGRATED_BACKBONES


def test_every_migrated_backbone_has_a_family_row_and_no_row_is_orphaned() -> None:
    named = {n for names in FAMILY_MOVES for n in names}
    assert named == set(MIGRATED_BACKBONES)
