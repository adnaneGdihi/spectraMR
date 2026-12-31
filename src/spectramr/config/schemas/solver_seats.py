"""``physics.solvers``: which ``spectramr_io`` solver runs at which position of a model.

The key names the position and ``method`` the solver. Whether a solver may sit there is decided by
``infrastructure/physics/solver_positions.py``; this block refuses what needs no other part of the
config: an unknown position, method or parameter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "DataConsistencySeatConfig",
    "FitSeatConfig",
    "MuConfig",
    "ReportedSeatConfig",
    "SolverSeatConfig",
    "SolverSeatsConfig",
]

_CLOSED = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)


def _solver_row(method: str) -> Mapping[str, Any]:
    """The library's row of ``method``; raises with the legal names otherwise."""
    try:
        from spectramr.core.native_extension import solver_row

        return solver_row(method)
    except ImportError as exc:
        raise ValueError(
            f"physics.solvers: spectramr_io.solvers cannot be imported ({exc}), so no solver runs."
        ) from exc
    except ValueError as exc:
        raise ValueError(f"physics.solvers: unknown method {exc}") from exc


class SolverSeatConfig(BaseModel):
    """One solver and its own parameters."""

    model_config = _CLOSED

    method: str = Field(description="A name of spectramr_io.solvers.list_solvers().")
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="The solver's own parameters; an unset one takes the library's default.",
    )

    @model_validator(mode="after")
    def validate_names(self) -> SolverSeatConfig:
        table = _solver_row(self.method)["parameters"]
        if unknown := sorted(set(self.params) - set(table)):
            raise ValueError(
                f"physics.solvers: {self.method} has no parameter(s) {unknown}; it takes "
                f"{sorted(table)}."
            )
        return self


class FitSeatConfig(SolverSeatConfig):
    """A fit in front of the network."""

    drift_order: int | None = Field(
        default=None,
        strict=True,
        description="Order of the polynomial field drift taken off a solver's temperature over "
        "the map drift_reference; unset leaves the drift in. The solver states its limits.",
    )


class MuConfig(BaseModel):
    """The weight of ``mu/2 |x - network|^2`` in the data-consistency step."""

    model_config = _CLOSED

    init: float = Field(gt=0, description="The weight, or its start when it is learnable.")
    learnable: bool = Field(default=False, description="Train the weight with the network.")


class DataConsistencySeatConfig(SolverSeatConfig):
    """The solver of the data-consistency step of every stage."""

    mu: MuConfig | None = Field(
        default=None, description="The weight of the pull towards the network's image."
    )

    @model_validator(mode="after")
    def validate_one_weight(self) -> DataConsistencySeatConfig:
        if self.mu is not None and "mu" in self.params:
            raise ValueError(
                "physics.solvers.data_consistency: the weight is stated twice, in mu and in "
                "params.mu; keep mu."
            )
        return self


class ReportedSeatConfig(SolverSeatConfig):
    """A solver behind the network."""

    report_only: bool = Field(
        default=False,
        description="No loss reads the result, so the solver needs no gradient. Required when a "
        "trainable network feeds it.",
    )


class SolverSeatsConfig(BaseModel):
    """The solvers of a model by position, in the order they run."""

    model_config = _CLOSED

    kspace_fill: SolverSeatConfig | None = Field(
        default=None, description="Before the network: measured k-space to filled k-space."
    )
    coil_maps: SolverSeatConfig | None = Field(
        default=None,
        description="Before the network: k-space to coil maps, which every later position uses.",
    )
    initial_recon: SolverSeatConfig | None = Field(
        default=None, description="Before the network: k-space to the network's input image."
    )
    input_fit: FitSeatConfig | None = Field(
        default=None, description="Before the network: data to the parameter maps it refines."
    )
    data_consistency: DataConsistencySeatConfig | None = Field(
        default=None,
        description="Inside the network: the data-consistency step of every stage, on the "
        "measured k-space and mask.",
    )
    image_step: ReportedSeatConfig | None = Field(
        default=None, description="After the network: its image to an image."
    )
    output_fit: ReportedSeatConfig | None = Field(
        default=None, description="After the network: its image to parameter maps."
    )

    @model_validator(mode="before")
    @classmethod
    def refuse_unknown_position(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and (unknown := sorted(set(data) - set(cls.model_fields))):
            raise ValueError(
                f"physics.solvers: unknown position(s) {unknown}; one of {list(cls.model_fields)}."
            )
        return data

    @model_validator(mode="after")
    def validate_one_input(self) -> SolverSeatsConfig:
        if not self.declared():
            raise ValueError(
                "physics.solvers names no position; remove the block, or name one of "
                f"{list(type(self).model_fields)}."
            )
        if self.initial_recon is not None and self.input_fit is not None:
            raise ValueError(
                "physics.solvers: initial_recon and input_fit both make the network's input; keep "
                "one of them."
            )
        return self

    def declared(self) -> dict[str, SolverSeatConfig]:
        """The declared seats by position, in the order they run."""
        seats = {name: getattr(self, name) for name in type(self).model_fields}
        return {name: seat for name, seat in seats.items() if seat is not None}
