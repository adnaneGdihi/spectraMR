"""Where a library solver may run in a model, and why it may not.

The one owner of ``physics.solvers.<position>`` (proven by
``verification/bend/construct/solver_position``). Every fact comes from the solver's own
row (``spectramr_io.solvers.solver_meta``); no solver is named here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from spectramr.domain.exceptions import ConfigurationError


class Position(StrEnum):
    """A seat in the model, in the order the seats run."""

    KSPACE_FILL = "kspace_fill"  #: before the network: measured k-space to filled k-space
    COIL_MAPS = "coil_maps"  #: before the network: k-space to coil maps (and an image)
    INITIAL_RECON = "initial_recon"  #: before the network: k-space to its input image
    INPUT_FIT = "input_fit"  #: before the network: data to parameter maps the network refines
    DATA_CONSISTENCY = "data_consistency"  #: in every stage: argmin |Ax-y|^2 + mu |x - network|^2
    IMAGE_STEP = "image_step"  #: after the network: image to image
    OUTPUT_FIT = "output_fit"  #: after the network: its image to parameter maps


class Gradient(StrEnum):
    """What the seat does with the gradient of the network upstream of it."""

    NOT_NEEDED = "not_needed"  #: nothing trainable is upstream
    EXACT = "exact"  #: the backward pass solves the same system again
    DETACHED = "detached"  #: the arm declares the result reported only, not trained on


class Refusal(StrEnum):
    """The first condition the pair breaks, in the order they are checked."""

    WRONG_DOMAIN = "wrong_domain"
    NO_REFERENCE = "no_reference"
    NO_SLOT = "no_slot"
    MISSING_INPUT = "missing_input"
    WRONG_PHASE = "wrong_phase"
    WRONG_SAMPLING = "wrong_sampling"
    NO_GRADIENT = "no_gradient"


@dataclass(frozen=True)
class SolverFacts:
    """What a solver's row says that decides its seat."""

    reads: str  #: ``kspace``, ``image`` or ``coil_images``
    #: ``kspace``, ``image``, ``coil_maps``, ``image_and_coils`` (both) or ``parameters``
    gives: str
    takes_reference: bool  #: pulls towards an image it is handed (``x_ref``)
    differentiable: bool  #: the image is linear in the reference


@dataclass(frozen=True)
class ArmFacts:
    """What the arm supplies to the seat."""

    trainable_upstream: bool
    report_only: bool  #: the arm declares that no loss reads the result
    has_slot: bool  #: the model runs a data-consistency step per stage
    inputs_delivered: bool  #: every required array, map and coupled axis has an owner
    phase_kept: bool  #: the data carry the sign or phase the solver reads
    sampling_fits: bool  #: trajectory and mask pattern are ones the solver accepts


@dataclass(frozen=True)
class SeatPlan:
    """The seat is built with ``gradient``, or refused with ``refusal``; never both."""

    gradient: Gradient | None = None
    refusal: Refusal | None = None


_READS: dict[Position, frozenset[str]] = {
    Position.KSPACE_FILL: frozenset({"kspace"}),
    Position.COIL_MAPS: frozenset({"kspace"}),
    Position.INITIAL_RECON: frozenset({"kspace"}),
    Position.INPUT_FIT: frozenset({"kspace", "image", "coil_images"}),
    Position.DATA_CONSISTENCY: frozenset({"kspace"}),
    Position.IMAGE_STEP: frozenset({"image"}),
    Position.OUTPUT_FIT: frozenset({"image"}),
}
_GIVES: dict[Position, frozenset[str]] = {
    Position.KSPACE_FILL: frozenset({"kspace"}),
    Position.COIL_MAPS: frozenset({"coil_maps", "image_and_coils"}),
    Position.INITIAL_RECON: frozenset({"image", "image_and_coils"}),
    Position.INPUT_FIT: frozenset({"parameters"}),
    Position.DATA_CONSISTENCY: frozenset({"image"}),
    Position.IMAGE_STEP: frozenset({"image"}),
    Position.OUTPUT_FIT: frozenset({"parameters"}),
}
#: Seats that run on the network's output, so a trainable network needs their gradient.
AFTER_NETWORK: frozenset[Position] = frozenset(
    {Position.DATA_CONSISTENCY, Position.IMAGE_STEP, Position.OUTPUT_FIT}
)
#: Those of them that take the finished output, not one stage of the network.
BEHIND_NETWORK: frozenset[Position] = AFTER_NETWORK - {Position.DATA_CONSISTENCY}
#: Seats that make the network's input, in the order they run.
BEFORE_NETWORK: tuple[Position, ...] = tuple(p for p in Position if p not in AFTER_NETWORK)


def solver_facts(meta: Mapping[str, Any]) -> SolverFacts:
    """Read the deciding facts off a ``solver_meta`` row."""
    outputs = {name for name, _, _ in meta["outputs"]}
    accepted = {*meta["required"], *meta["optional"]}
    if meta["task"] == "parameter_mapping":
        gives = "parameters"
    elif "maps" in outputs:
        # Maps returned with k-space hold no image for the network to start from.
        gives = "image_and_coils" if "image" in outputs else "coil_maps"
    else:
        # A combined image is one root sum of squares away from the coil images.
        gives = "image" if meta["output_domain"] == "coil_images" else meta["output_domain"]
    return SolverFacts(
        reads=meta["input_domain"],
        gives=gives,
        takes_reference="x_ref" in accepted,
        # `linear` speaks of the data. A solver that takes a training series weighs by its
        # distance from the reference, so its image is not linear in the reference.
        differentiable=bool(meta["linear"])
        and "x_ref" in accepted
        and "training" not in meta["arrays"],
    )


def seat_plan(solver: SolverFacts, position: Position, arm: ArmFacts) -> SeatPlan:
    """Build the solver at ``position`` or name the first condition it breaks."""
    if solver.reads not in _READS[position] or solver.gives not in _GIVES[position]:
        return SeatPlan(refusal=Refusal.WRONG_DOMAIN)
    if position is Position.DATA_CONSISTENCY:
        if not solver.takes_reference:
            return SeatPlan(refusal=Refusal.NO_REFERENCE)
        if not arm.has_slot:
            return SeatPlan(refusal=Refusal.NO_SLOT)
    if not arm.inputs_delivered:
        return SeatPlan(refusal=Refusal.MISSING_INPUT)
    if not arm.phase_kept:
        return SeatPlan(refusal=Refusal.WRONG_PHASE)
    if not arm.sampling_fits:
        return SeatPlan(refusal=Refusal.WRONG_SAMPLING)
    if position not in AFTER_NETWORK or not arm.trainable_upstream:
        return SeatPlan(gradient=Gradient.NOT_NEEDED)
    if position is Position.DATA_CONSISTENCY:
        if solver.differentiable:
            return SeatPlan(gradient=Gradient.EXACT)
    elif arm.report_only:
        return SeatPlan(gradient=Gradient.DETACHED)
    return SeatPlan(refusal=Refusal.NO_GRADIENT)


def positions_of(solver: SolverFacts) -> tuple[Position, ...]:
    """The seats whose domains and reference fit the solver, whatever the arm supplies."""
    ideal = ArmFacts(False, False, True, True, True, True)
    return tuple(p for p in Position if seat_plan(solver, p, ideal).refusal is None)


def parse_position(name: str) -> Position:
    """The seat called ``name``; raises with the legal names otherwise."""
    try:
        return Position(name)
    except ValueError as exc:
        legal = ", ".join(p.value for p in Position)
        raise ConfigurationError(
            f"physics.solvers: unknown position {name!r}; one of {legal}."
        ) from exc
