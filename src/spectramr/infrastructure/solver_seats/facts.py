"""The one judgement of ``physics.solvers``: the builder acts on it and the audit reports it.

:func:`judge_seats` finds the facts of each seat (trainable upstream, slot, inputs, phase, sampling),
lets ``solver_positions.seat_plan`` decide, and names what else of the arm forbids the seats. What only
the data can say is listed in ``checked_at_run`` and raises at the solve.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.data.index.manifest_v1 import ManifestAbsentError
from spectramr.data.index.solver_items_index import ROUTE as ITEMS
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.solver_positions import (
    AFTER_NETWORK,
    ArmFacts,
    Position,
    Refusal,
    parse_position,
    seat_plan,
    solver_facts,
)
from spectramr.infrastructure.solver_seats.build import declares_seats, make_seat, slot_layer
from spectramr.infrastructure.solver_seats.fit_call import fit_data_defects
from spectramr.infrastructure.solver_seats.fit_rules import fit_scoring_defects, target_map_defects
from spectramr.infrastructure.solver_seats.item_facts import Declared, ItemWalk, walk_items
from spectramr.infrastructure.solver_seats.network_facts import (
    arm_defects,
    has_slot,
    is_trained,
    network_class,
    network_reads,
)
from spectramr.infrastructure.solver_seats.plane_facts import (
    KSPACE,
    SERIES,
    PlaneState,
    plane_conditions,
)
from spectramr.infrastructure.solver_seats.requirements import regime_defects, scale_defects
from spectramr.infrastructure.solver_seats.verdict import ArmSeats, Condition, Defect, Seat
from spectramr.models.generators.classical_recon_item_checks import item_parameters
from spectramr.models.generators.classical_recon_library import solver_meta
from spectramr.models.generators.classical_recon_outputs import returns_maps
from spectramr.models.generators.classical_recon_thermometry import drift_option

__all__ = ["judge_seats", "require_seats"]

_AT_RUN = (
    "the coil count of the k-space against that of the maps",
    "the mask as drawn against the solver's sampling, centre block and lines per coil",
    "the shape and value range of every array the solver reads",
    "every quality limit the solver's row marks `raise`",
)
_AT_RUN_ITEMS = (
    "the item's mask: a regular lattice is refused for a solver of incoherent samples",
    "the planes of the refined tensor against model.in_channels",
    "whether the item's numbers have the sign or phase its record states",
)
_AT_RUN_SLOT = ("the error a truncated solve leaves in the gradient",)

_Stated = list[tuple[Position, Any, dict[str, Any]]]


def judge_seats(settings: Any) -> ArmSeats | None:
    """The verdict on ``settings.physics.solvers``; ``None`` when the arm declares no seat."""
    if not declares_seats(settings):
        return None
    stated: _Stated = [
        (parse_position(name), seat, solver_meta(seat.method))
        for name, seat in settings.physics.solvers.declared().items()
    ]
    cls, data = network_class(settings), settings.data
    on_items = data.dataset_type == ITEMS
    route = ITEMS if on_items else _route(settings)
    if route is None:
        said = (
            "seats run on a loader of Cartesian k-space, on data.dataset_type: quantitative "
            f"(contrasts) or on {ITEMS}, not on {data.dataset_type!r}"
        )
        return ArmSeats("none", "image", (), (("data.dataset_type", said),))
    wrong = arm_defects(settings, cls, route)
    wrong += [
        d
        for position, _, meta in stated
        for d in regime_defects(settings, meta, f"{meta['name']} at {position}")
    ]
    conditions: dict[Position, tuple[Condition, ...]] = {}
    reads, domain, stamp = "image", None, {}
    if on_items:
        walk = _on_items(settings, stated, wrong)
        conditions = {position: walk.of(position) for position, *_ in stated}
        domain = next(iter(walk.domains), None)
        stamp = {"items": walk.items, "simulated_items": walk.simulated}
    else:
        state = PlaneState(settings, route)
        for position, seat, meta in stated:
            conditions[position] = tuple(plane_conditions(state, position, meta, seat.params))
            state.after(position)
            wrong += scale_defects(settings, meta) if route == KSPACE else []
        reads, found = network_reads(
            settings, cls, state, makes_image=Position.INITIAL_RECON in conditions
        )
        wrong += found
        wrong += _series_defects(settings, stated) if route == SERIES else []
    wrong += _coil_defects(stated)
    seats = tuple(
        _judged(settings, cls, position, seat, meta, conditions[position])
        for position, seat, meta in stated
    )
    wrong += [
        d for seat in seats if seat.plan.refusal is None for d in _unbuildable(settings, seat)
    ]
    cautions: list[Defect] = []
    slot = next((seat for seat in seats if seat.position is Position.DATA_CONSISTENCY), None)
    if slot is not None and slot.plan.refusal is None and not wrong:
        refused, cautions = _gradient_error(settings, slot)
        wrong += refused
    checked = _AT_RUN + (_AT_RUN_ITEMS if on_items else ())
    checked += _AT_RUN_SLOT if Position.DATA_CONSISTENCY in conditions else ()
    return ArmSeats(
        route, reads, seats, tuple(dict.fromkeys(wrong)), checked, domain, stamp, tuple(cautions)
    )


def require_seats(settings: Any) -> ArmSeats | None:
    """:func:`judge_seats`, raising with every refusal and the key it speaks of."""
    judged = judge_seats(settings)
    if judged is not None and (defects := judged.defects()):
        raise ConfigurationError(
            "physics.solvers: " + " | ".join(f"[{key}] {text}" for key, text in defects)
        )
    return judged


def _route(settings: Any) -> str | None:
    """The kind of batch the loader serves to the seats, ``None`` for one they do not read."""
    from spectramr.infrastructure.training.utils.domain_inference import loader_serves_kspace
    from spectramr.models.generators.classical_recon_axes import KSPACE_SERIES
    from spectramr.models.generators.classical_recon_noncartesian import SAMPLES_ROUTE

    data = settings.data
    if data.dataset_type in (KSPACE_SERIES, SAMPLES_ROUTE):
        return None
    if data.dataset_type == "quantitative":
        block = data.quantitative
        return SERIES if block.enabled and block.input_source != "maps" else None
    return KSPACE if loader_serves_kspace(settings) else None


def _judged(
    settings: Any,
    cls: type,
    position: Position,
    seat: Any,
    meta: Mapping[str, Any],
    found: tuple[Condition, ...],
) -> Seat:
    """The facts of one seat and the plan they lead to."""
    broken = {condition.refusal for condition in found}
    # A learnable mu needs the solver's gradient even behind a network that is not trained.
    learns = getattr(getattr(seat, "mu", None), "learnable", False)
    facts = ArmFacts(
        trainable_upstream=position in AFTER_NETWORK and (is_trained(settings, cls) or learns),
        report_only=getattr(seat, "report_only", False),
        has_slot=has_slot(cls),
        inputs_delivered=Refusal.MISSING_INPUT not in broken,
        phase_kept=Refusal.WRONG_PHASE not in broken,
        sampling_fits=Refusal.WRONG_SAMPLING not in broken,
    )
    plan = seat_plan(solver_facts(meta), position, facts)
    drift = getattr(seat, "drift_order", None)
    return Seat(position, meta, dict(seat.params), facts, plan, found, drift)


def _unbuildable(settings: Any, seat: Seat) -> list[Defect]:
    """Why the solver refuses its parameters: the seat is built, not guessed at."""
    try:
        drift_option(seat.meta, seat.drift_order)
    except ValueError as exc:
        return [(f"{seat.key}.drift_order", str(exc).removeprefix("classical_recon: "))]
    try:
        if seat.position is Position.DATA_CONSISTENCY:
            slot_layer(settings)
        else:
            make_seat(settings, seat.meta, seat.params, seat.drift_order)
    except (TypeError, ValueError, ConfigurationError) as exc:
        said = str(exc).removeprefix("classical_recon: ")
        return [(f"{seat.key}.params", f"{seat.meta['name']} at {seat.position}: {said}")]
    return []


def _gradient_error(settings: Any, slot: Seat) -> tuple[list[Defect], list[Defect]]:
    """``(refused, cautions)``: the layer's own limits on a solve too short for its gradient."""
    from spectramr.infrastructure.physics.solver_layer import REFUSE_ABOVE, WARN_ABOVE

    layer = slot_layer(settings)
    error = layer.stated_error() if slot.facts.trainable_upstream else None
    if error is None or error <= WARN_ABOVE:
        return [], []
    limit = REFUSE_ABOVE if error > REFUSE_ABOVE else WARN_ABOVE
    said = f"{layer.truncation_advice(error, layer.params['mu'])} The limit is {limit:.0%}."
    found = [(f"{slot.key}.params", said)]
    return (found, []) if limit == REFUSE_ABOVE else ([], found)


def _series_defects(settings: Any, stated: _Stated) -> list[Defect]:
    """A contrast series is fitted, and its maps are scored as those of a fit without a network."""
    fit = next(((seat, meta) for p, seat, meta in stated if p is Position.INPUT_FIT), None)
    if fit is None:
        said = "a contrast series reaches a network of parameter maps through an input_fit"
        return [("physics.solvers.input_fit", said)]
    seat, meta = fit
    if not returns_maps(meta):
        return []  # the wrong domain, which the plan says
    where = "physics.solvers.input_fit.params"
    out = fit_scoring_defects(settings, meta) + target_map_defects(settings.data, meta)
    return out + fit_data_defects(settings, meta, seat.params, None, where, seat.drift_order)


def _on_items(settings: Any, stated: _Stated, wrong: list[Defect]) -> ItemWalk:
    """The conditions the records break; ``wrong`` gains what the arm contradicts itself."""
    from spectramr.infrastructure.solver_seats.item_route import (
        item_arm_defects,
        simulated_defects,
    )

    fitted = any(returns_maps(meta) for _, _, meta in stated)
    wrong += item_arm_defects(settings, "a seated network", fitted=fitted)
    seats = []
    for position, seat, meta in stated:
        given = dict(seat.params)
        if getattr(seat, "mu", None) is not None:
            given["mu"] = seat.mu.init
        try:
            drift = getattr(seat, "drift_order", None)
            seats.append(Declared(position, meta, item_parameters(meta, given), given, drift))
        except ValueError as exc:
            wrong.append((f"physics.solvers.{position}.params", str(exc)))
    if not (settings.data.source.index_path and settings.data.solver_items.score):
        return ItemWalk()
    try:
        walk = walk_items(settings.data, seats)
    except ManifestAbsentError:
        return ItemWalk()  # not on this machine; the build raises there
    except ValueError as exc:
        wrong.append(("data.source.index_path", str(exc)))
        return ItemWalk()
    wrong += walk.defects + simulated_defects(settings, walk.simulated)
    if len(walk.domains) > 1:
        said = f"the items hold data of the domains {sorted(walk.domains)}: one arm reads one"
        wrong.append(("data.source.index_path", said))
    return walk


def _coil_defects(stated: _Stated) -> list[Defect]:
    """A map solver that also returns k-space has made coils nobody measured."""
    maps = next((meta for p, _, meta in stated if p is Position.COIL_MAPS), None)
    slot = any(p is Position.DATA_CONSISTENCY for p, *_ in stated)
    if maps is None or not slot or "kspace" not in {o[0] for o in maps["outputs"]}:
        return []
    said = (
        f"{maps['name']} returns maps of coils it adds to the k-space, and data_consistency runs on "
        "the measured coils: choose another solver at one of the two positions"
    )
    return [("physics.solvers.coil_maps", said)]
