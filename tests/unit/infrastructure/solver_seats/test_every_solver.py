"""Every method of the installed library has a seat that a config names and the pipeline fills.

Held to the method run without a network: the probe network starts at the identity, so a seat that
hands over another array, axis or map than the method's own shows in the score.
"""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io.solvers", reason="solves NOT TESTED: no solvers")

from spectramr_io import solvers

from spectramr.infrastructure.physics.solver_positions import Position, positions_of, solver_facts
from tests.unit.data import _solver_items as items
from tests.unit.infrastructure.solver_seats import _arms

ROWS = {name: solvers.solver_meta(name) for name in solvers.list_solvers()}
SEATS = [
    (name, position)
    for name, meta in sorted(ROWS.items())
    for position in positions_of(solver_facts(meta))
    if position is not Position.DATA_CONSISTENCY
]


def test_every_solver_has_a_seat_outside_the_network() -> None:
    # At least the pinned release's 110, so an emptied listing does not pass.
    assert {name for name, _ in SEATS} == set(ROWS) and len(ROWS) >= 110


@pytest.mark.parametrize(("name", "position"), SEATS, ids=lambda x: str(x))
def test_a_named_solver_runs_in_its_seat(tmp_path, name, position) -> None:
    item, score, channels = _arms.referenced(name, position)
    given = _arms.arm(tmp_path, item, score, channels, _arms.seat_of(name, position))
    metrics, generator = items.validation_pass(given)
    assert metrics["val_batches_failed"] == 0 < metrics["val_batches_attempted"]
    assert list(generator.solver_record["seats"]) == [position.value]
    if not ROWS[name]["draws"]:  # those take the seed of the run
        assert all(metrics[f"val_{reference}_nmse"] < 1e-6 for reference in score), metrics


INSIDE = [
    name
    for name, meta in sorted(ROWS.items())
    if Position.DATA_CONSISTENCY in positions_of(solver_facts(meta))
]


@pytest.mark.parametrize("name", INSIDE)
def test_a_solver_with_a_reference_runs_inside_the_network(tmp_path, name) -> None:
    """In front: a zero-filled image or the item's own; inside: the solver on the measurement."""
    facts = solver_facts(ROWS[name])
    item, score, channels = _arms.referenced(name, Position.INITIAL_RECON)
    seats = _arms.seat_of(name, Position.INITIAL_RECON) | _arms.slot_of(name)
    frozen = {} if facts.differentiable else {"training": {"validate_only": True}}
    given = _arms.arm(tmp_path, item, score, channels, seats, **frozen)
    metrics, generator = items.validation_pass(given)
    assert metrics["val_batches_failed"] == 0 < metrics["val_batches_attempted"]
    assert generator.solver_record["declared"]["data_consistency"]["method"] == name
    # Pulled towards its own answer, the solver moves less than half of the way it came.
    assert metrics["val_image_nmse"] < 0.2
