"""Every fate in the child-node move table is one the migrator knows."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.child_node_moves import CHILD_NODE_MOVES, fate_kind


def test_every_fate_has_a_known_kind() -> None:
    for moves in CHILD_NODE_MOVES.values():
        for move in moves.values():
            assert {fate_kind(f) for f in move.params.values()} <= {
                "params",
                "owner",
                "intrinsic",
                "dead",
            }


def test_an_unknown_fate_raises() -> None:
    with pytest.raises(ValueError, match="unknown child-node fate"):
        fate_kind("gone:somewhere")


def test_a_dropped_fate_carries_its_reason() -> None:
    for moves in CHILD_NODE_MOVES.values():
        for move in moves.values():
            for fate in move.params.values():
                if fate_kind(fate) in {"intrinsic", "dead"}:
                    assert fate.split(":", 1)[1].strip()
