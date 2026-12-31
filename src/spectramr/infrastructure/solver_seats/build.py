"""Build the seats :func:`~spectramr.infrastructure.solver_seats.facts.judge_seats` admits.

Training, inference and the audit's forward probe construct a generator, then call
:func:`seat_solvers`; without ``physics.solvers`` it returns the generator it was given.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from torch import nn

from spectramr.data.index.solver_items_index import ROUTE as ITEMS_ROUTE
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.solver_positions import Position

__all__ = ["declares_seats", "make_seat", "seat_solvers", "slot_layer", "slot_solver"]

logger = logging.getLogger(__name__)


def declares_seats(settings: Any) -> bool:
    """The arm names a solver under ``physics.solvers``."""
    return getattr(getattr(settings, "physics", None), "solvers", None) is not None


def make_seat(
    settings: Any,
    meta: Mapping[str, Any],
    params: Mapping[str, Any],
    drift_order: int | None = None,
) -> nn.Module:
    """The solver of ``meta`` with the geometry, scan values and items the data block states."""
    from spectramr.infrastructure.builders.generator_contract import resolve_contract
    from spectramr.infrastructure.builders.generator_kwargs_geometry import inject_solver_inputs
    from spectramr.models.generators.classical_recon import ClassicalRecon
    from spectramr.models.generators.classical_recon_outputs import expected_out_channels

    kwargs: dict[str, Any] = {"method": meta["name"], "drift_order": drift_order}
    contract = resolve_contract(model_cls=ClassicalRecon)
    inject_solver_inputs(settings, kwargs, contract, ClassicalRecon, {})
    # The seat is handed complex coils; its widths only have to agree with each other.
    out = expected_out_channels(meta, 2) or 1
    return ClassicalRecon(2, out, solver_params=dict(params), **kwargs)


def slot_layer(settings: Any) -> Any:
    """The ``SolverLayer`` of ``physics.solvers.data_consistency``, or ``None`` without one."""
    seat = settings.physics.solvers.data_consistency if declares_seats(settings) else None
    if seat is None:
        return None
    from spectramr.infrastructure.physics.solver_layer import MuSpec, solver_layer

    mu = None if seat.mu is None else MuSpec(init=seat.mu.init, learnable=seat.mu.learnable)
    return solver_layer(seat.method, params=dict(seat.params), mu=mu)


def slot_solver(settings: Any) -> nn.Module | None:
    """The solver for the network's data-consistency steps, or ``None`` when none is declared."""
    layer = slot_layer(settings)
    if layer is None or settings.data.dataset_type != ITEMS_ROUTE:
        return layer
    from spectramr.models.generators.classical_recon_library import solver_meta
    from spectramr.models.generators.solver_seats import SlotSolver

    return SlotSolver(layer, solver_meta(layer.method))


def seat_solvers(network: nn.Module, settings: Any) -> nn.Module:
    """``network`` inside its seats, or ``network`` itself when the arm declares none.

    Raises:
        ConfigurationError: a seat the arm cannot fill, with every reason.
    """
    if not declares_seats(settings):  # before the imports, which load every solver's helpers
        return network
    from spectramr.infrastructure.solver_seats.facts import require_seats
    from spectramr.models.generators.solver_seats import SeatedGenerator, SlotSolver

    judged = require_seats(settings)
    if judged is None:
        return network
    seats = {
        seat.position.value: make_seat(settings, seat.meta, seat.params, seat.drift_order)
        for seat in judged.seats
        if seat.position is not Position.DATA_CONSISTENCY
    }
    slot = judged.seat(Position.DATA_CONSISTENCY)
    layers = [m for m in network.modules() if isinstance(m, SlotSolver)]
    if slot is not None and not _holds(network, slot.meta["name"]):
        raise ConfigurationError(
            f"physics.solvers.data_consistency: {type(network).__name__} was built without "
            f"{slot.meta['name']} in its slot."
        )
    if len(layers) > 1:
        raise ConfigurationError("physics.solvers.data_consistency: one solver fills every step.")
    data, declared = settings.data, settings.physics.solvers.declared()
    seated = SeatedGenerator(
        network,
        seats,
        reads=judged.reads,
        in_channels=settings.model.in_channels,
        target_maps=data.quantitative.target_maps if judged.reads == "maps" else (),
        on_items=judged.route == ITEMS_ROUTE,
        domain=judged.domain,
        slot=layers[0] if layers else None,
        record=judged.record({name: seat.model_dump() for name, seat in declared.items()}),
    )
    logger.info("[physics.solvers] %s", " -> ".join(judged.order(type(network).__name__)))
    return seated


def _holds(network: nn.Module, method: str) -> bool:
    """A solver layer of ``method`` is registered somewhere in ``network``."""
    from spectramr.infrastructure.physics.solver_layer import SolverLayer

    return any(isinstance(m, SolverLayer) and m.method == method for m in network.modules())
