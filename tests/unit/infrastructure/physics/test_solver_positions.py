"""A solver's row decides its seats (``solver_positions``); the decision itself is proven in
``tests/verification/bend/test_bend_solver_position.py``."""

from __future__ import annotations

import pytest

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.solver_positions import (
    BEFORE_NETWORK,
    BEHIND_NETWORK,
    Position,
    parse_position,
    positions_of,
    solver_facts,
)


def _row(output_domain: str, *outputs: str) -> dict:
    return {
        "task": "reconstruction",
        "input_domain": "kspace",
        "output_domain": output_domain,
        "outputs": [(name, "complex64", "") for name in outputs],
        "required": ["mask"],
        "optional": [],
        "arrays": {},
        "linear": False,
    }


def test_maps_without_an_image_are_no_initial_reconstruction() -> None:
    """Virtual conjugate coils return k-space and maps; the network has no image to start from."""
    facts = solver_facts(_row("kspace", "kspace", "maps", "phase"))
    assert positions_of(facts) == (Position.COIL_MAPS,)


def test_a_joint_solver_serves_both_seats() -> None:
    facts = solver_facts(_row("image_and_coils", "image", "maps"))
    assert positions_of(facts) == (Position.COIL_MAPS, Position.INITIAL_RECON)


def test_an_unknown_position_raises() -> None:
    assert parse_position("coil_maps") is Position.COIL_MAPS
    with pytest.raises(ConfigurationError, match="unknown position 'coilmaps'"):
        parse_position("coilmaps")


def test_the_groups_split_the_seats_in_the_order_they_run() -> None:
    behind = [p for p in Position if p in BEHIND_NETWORK]
    assert [*BEFORE_NETWORK, Position.DATA_CONSISTENCY, *behind] == list(Position)
