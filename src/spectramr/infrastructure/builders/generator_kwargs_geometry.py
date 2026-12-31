"""Hand a solver the volume geometry, the scan values and what else the data block states."""

from __future__ import annotations

from typing import Any

from spectramr.data.index.solver_items_index import ROUTE as ITEMS_ROUTE
from spectramr.infrastructure.solver_seats.build import slot_solver
from spectramr.models.generators.classical_recon_scan import (
    field_strength_conflict,
    parameter_values,
)
from spectramr.models.generators.classical_recon_volumes import geometry_parameters


def inject_field_geometry(
    config: Any, kwargs: dict[str, Any], contract: Any, owners: dict[str, str]
) -> None:
    """Set ``field_geometry`` on a constructor that names it, from the data block alone."""
    if "field_geometry" not in contract.accepted:
        return
    if "field_geometry" in kwargs:
        raise ValueError(
            "model.model_kwargs.field_geometry is framework-owned: state "
            "data.quantitative.voxel_size_mm and field_direction."
        )
    block = getattr(getattr(config, "data", None), "quantitative", None)
    if getattr(block, "voxel_size_mm", None) is None:
        return
    kwargs["field_geometry"] = geometry_parameters(block.voxel_size_mm, block.field_direction)
    owners["field_geometry"] = "data.quantitative"


def inject_scan_values(
    config: Any, kwargs: dict[str, Any], contract: Any, owners: dict[str, str]
) -> None:
    """Set ``scan_values`` on a constructor that names it, from ``data.acquisition_metadata``."""
    if "scan_values" not in contract.accepted:
        return
    if "scan_values" in kwargs:
        raise ValueError(
            "model.model_kwargs.scan_values is framework-owned: state "
            "data.acquisition_metadata.defaults."
        )
    if conflict := field_strength_conflict(config):
        raise ValueError(conflict)
    if values := parameter_values(kwargs.get("method"), getattr(config, "data", None)):
        kwargs["scan_values"] = values
        owners["scan_values"] = "data.acquisition_metadata"


def inject_input_holds(
    config: Any, kwargs: dict[str, Any], contract: Any, owners: dict[str, str]
) -> None:
    """Set ``input_holds`` on a constructor that names it, when the images are not magnitudes."""
    if "input_holds" not in contract.accepted:
        return
    if "input_holds" in kwargs:
        raise ValueError(
            "model.model_kwargs.input_holds is framework-owned: state data.quantitative.input_holds."
        )
    data = getattr(config, "data", None)
    holds = getattr(getattr(data, "quantitative", None), "input_holds", "magnitude")
    if getattr(data, "dataset_type", None) == "quantitative" and holds != "magnitude":
        kwargs["input_holds"] = holds
        owners["input_holds"] = "data.quantitative"


def inject_solver_items(
    config: Any, kwargs: dict[str, Any], contract: Any, owners: dict[str, str]
) -> None:
    """Set ``solver_items`` on a constructor that names it, when the loader serves such items."""
    if "solver_items" not in contract.accepted:
        return
    if "solver_items" in kwargs:
        raise ValueError(
            "model.model_kwargs.solver_items is framework-owned: set data.dataset_type: "
            f"{ITEMS_ROUTE} and data.solver_items."
        )
    data = getattr(config, "data", None)
    if data is not None and getattr(data, "dataset_type", None) == ITEMS_ROUTE:
        kwargs["solver_items"] = data.solver_items.model_dump()
        owners["solver_items"] = "data.solver_items"


def inject_solver_inputs(
    config: Any, kwargs: dict[str, Any], contract: Any, model_cls: Any, owners: dict[str, str]
) -> None:
    """What the data block states for a solver, and the solver of the model's own slot."""
    inject_field_geometry(config, kwargs, contract, owners)
    inject_scan_values(config, kwargs, contract, owners)
    inject_input_holds(config, kwargs, contract, owners)
    inject_solver_items(config, kwargs, contract, owners)
    inject_slot_solver(config, kwargs, model_cls, owners)


def inject_slot_solver(
    config: Any, kwargs: dict[str, Any], model_cls: Any, owners: dict[str, str]
) -> None:
    """Set ``data_consistency`` on a model with a slot for it, from ``physics.solvers``.

    A model without the slot is refused by ``solver_seats.facts``, which names the solver.
    """
    if getattr(model_cls, "solver_data_consistency_slot", False) is not True:
        return
    if "data_consistency" in kwargs:
        raise ValueError(
            "model.model_kwargs.data_consistency is framework-owned: name the solver under "
            "physics.solvers.data_consistency."
        )
    if (solver := slot_solver(config)) is not None:
        kwargs["data_consistency"] = solver
        owners["data_consistency"] = "physics.solvers.data_consistency"
