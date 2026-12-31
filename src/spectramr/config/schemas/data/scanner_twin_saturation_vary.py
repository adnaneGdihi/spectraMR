"""What of ``data.scanner_twin.saturation`` differs between patients and within a tissue: the values
of the exchanging pools. ``spectramr_io.pool_spread`` draws and bounds them. SIMULATED."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = ["PoolSpread", "PoolValuesSchema", "check_pool_values"]

#: Relative spread: of every ratio and rate, by tissue label and quantity, or the library's own table.
PoolSpread = float | Literal["table"] | dict[str, dict[str, float]]


class PoolValuesSchema(BaseModel):
    """The bound and dissolved pools beside water: ``spectramr_io.tissue_pools`` holds their values."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    solutes: tuple[str, ...] = Field(
        description="Dissolved pools beside the bound one, by the library's names; []: none. Each "
        "line of a pool makes the simulation dearer."
    )
    values: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="Pool values in place of the library's: tissue label to quantity to number.",
    )
    table: str | None = Field(
        None,
        description="The library's table of pool values, by its names; unset: standard.",
        json_schema_extra=LATE,
    )
    measured: tuple[str, ...] | None = Field(
        None,
        min_length=1,
        description="Quantities that must be measured: a tissue where one is an assumption is refused.",
        json_schema_extra=LATE,
    )
    lineshape: Literal["super_lorentzian", "gaussian", "lorentzian"] = Field(
        "super_lorentzian", description="Absorption line of the bound pool."
    )
    extrapolate: bool = Field(
        False, description="Use the pool values at fields the library has none for."
    )
    pool_cv: PoolSpread | None = Field(
        None,
        description="Spread of the pool ratios and rates between patients, a fraction: one number, "
        "label to quantity to number, or table for the library's estimates.",
        json_schema_extra=LATE,
    )
    pool_spatial_cv: PoolSpread | None = Field(
        None, description="As pool_cv, smoothly within a tissue.", json_schema_extra=LATE
    )
    pool_length_mm: float | None = Field(
        None, description="Length over which pool_spatial_cv varies.", json_schema_extra=LATE
    )


def _moves(spread: Any) -> bool:
    if isinstance(spread, dict):
        return any(cv for row in spread.values() for cv in row.values())
    return bool(spread)


def check_pool_values(row: Any, key: str = "scanner_twin.saturation") -> None:
    """Refuse the values and spreads of a pool that is not simulated, and a spread of zero."""
    simulated = {"bound", *row.solutes}
    if unread := [q for q in row.measured or () if q.split("_")[0] not in simulated]:
        raise ValueError(
            f"{key}.measured: {unread} belong to no pool of solutes {list(row.solutes)}"
        )
    for name in ("values", "pool_cv", "pool_spatial_cv"):
        table = getattr(row, name)
        if name != "values" and table is not None and not _moves(table):
            raise ValueError(f"{key}.{name}: {table} varies nothing: leave it out")
        for label, values in table.items() if isinstance(table, dict) else ():
            if unread := [q for q in values if q.split("_")[0] not in simulated]:
                raise ValueError(
                    f"{key}.{name}.{label}: {unread} belong to no pool of solutes {list(row.solutes)}"
                )
