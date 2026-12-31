"""What was found out about one arm's seats: the conditions a solver breaks, and the plan."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, NamedTuple

from spectramr.infrastructure.physics.solver_positions import (
    BEHIND_NETWORK,
    ArmFacts,
    Position,
    Refusal,
    SeatPlan,
    positions_of,
    solver_facts,
)

__all__ = ["ArmSeats", "Condition", "Defect", "Seat", "after_fill"]

Defect = tuple[str, str]


class Condition(NamedTuple):
    """A requirement of the solver's row that the arm does not meet, and the key that would."""

    refusal: Refusal
    key: str
    text: str


#: What filled k-space still is: sampled everywhere, its centre included.
_AFTER_A_FILL = ("any", "with_calibration")


def after_fill(meta: Mapping[str, Any]) -> Condition | None:
    """Why ``meta``'s solver cannot run on filled k-space, else ``None``."""
    if meta["sampling"] in _AFTER_A_FILL:
        return None
    text = f"{meta['name']} needs {meta['sampling']} sampling, and kspace_fill leaves no gaps"
    return Condition(Refusal.WRONG_SAMPLING, "physics.solvers.kspace_fill", text)


@dataclass(frozen=True)
class Seat:
    """One declared solver, judged."""

    position: Position
    meta: Mapping[str, Any]
    params: Mapping[str, Any]
    facts: ArmFacts
    plan: SeatPlan
    conditions: tuple[Condition, ...] = ()
    drift_order: int | None = None

    @property
    def key(self) -> str:
        """The yaml key of the seat."""
        return f"physics.solvers.{self.position}"

    def defects(self) -> list[Defect]:
        """Every reason the seat is refused: solver, position, condition and where it would fit."""
        if self.plan.refusal is None:
            return []
        solver = solver_facts(self.meta)
        fits = [p.value for p in positions_of(solver)]
        own = {
            Refusal.WRONG_DOMAIN: f"it takes {solver.reads} and gives {solver.gives}",
            Refusal.NO_REFERENCE: "its problem has no pull towards the network's image (x_ref)",
            Refusal.NO_SLOT: "the model has no data-consistency slot",
            Refusal.NO_GRADIENT: (
                "a gradient must pass it, since the network is trained or its mu is learnable, "
                "and it has no exact one"
                if self.position is Position.DATA_CONSISTENCY
                else "the network in front of it is trained and no loss may read a solver there: "
                "set report_only: true"
            ),
        }
        head = f"{self.meta['name']} at {self.position} is refused ({self.plan.refusal})"
        if self.plan.refusal in own:
            found = [(self.key, own[self.plan.refusal])]
        else:
            found = [(c.key, c.text) for c in self.conditions]
            found = found or [(self.key, "the arm does not meet the solver's row")]
        where = f"Its domains fit the position(s) {fits}." if fits else "It fits no position."
        return [(key, f"{head}: {text}. {where}") for key, text in found]


@dataclass(frozen=True)
class ArmSeats:
    """The seats of an arm in the order they run, and what else of the arm forbids them."""

    route: str
    reads: str
    seats: tuple[Seat, ...]
    arm_defects: tuple[Defect, ...] = ()
    #: What only the data can say; each is checked at the solve and raises there.
    checked_at_run: tuple[str, ...] = ()
    #: The domain of an item's data, on ``solver_items``.
    domain: str | None = None
    stamp: Mapping[str, Any] = field(default_factory=dict)
    #: What runs and is worth less than it looks; the audit warns of it.
    cautions: tuple[Defect, ...] = ()

    def defects(self) -> list[Defect]:
        """Everything that is refused, the seats' first."""
        return [d for seat in self.seats for d in seat.defects()] + list(self.arm_defects)

    def seat(self, position: Position) -> Seat | None:
        """The seat at ``position``."""
        return next((s for s in self.seats if s.position is position), None)

    def order(self, network: str) -> tuple[str, ...]:
        """The steps as they run, for the log and the provenance record."""
        slot = self.seat(Position.DATA_CONSISTENCY)
        inside = network if slot is None else f"{network}[{slot.meta['name']}]"
        behind = [s for s in self.seats if s.position in BEHIND_NETWORK]
        front = [s for s in self.seats if s not in behind and s is not slot]

        def names(seats: list[Seat]) -> list[str]:
            return [f"{s.position}={s.meta['name']}" for s in seats]

        return (*names(front), inside, *names(behind))

    def record(self, declared: Mapping[str, Any]) -> dict[str, Any]:
        """What provenance states of the seats beside each solver's own record."""
        found = self.seat(Position.COIL_MAPS)
        plans = {
            s.position.value: {"gradient": s.plan.gradient.value, "facts": asdict(s.facts)}
            for s in self.seats
            if s.plan.gradient is not None
        }
        return {
            "declared": dict(declared),
            "route": self.route,
            "domain": self.domain,
            "network_reads": self.reads,
            "coil_maps_from": "loader" if found is None else found.meta["name"],
            "plans": plans,
            "checked_at_run": list(self.checked_at_run),
            **self.stamp,
        }
