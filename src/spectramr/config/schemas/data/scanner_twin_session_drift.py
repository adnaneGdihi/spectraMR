"""``data.scanner_twin.scanners.*.session_drift``: how the field and the gradients of a scanner change from one
scan of a session to the next."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_ask import ask

__all__ = ["SessionDriftSchema", "check_session_drift", "drift_options"]


class SessionDriftSchema(BaseModel):
    """In the input scans alone. Every scan is taken at the drift of its start."""

    model_config = ConfigDict(
        protected_namespaces=(), extra="forbid", frozen=True, allow_inf_nan=False
    )

    ppm_per_hour: float = Field(0.0, description="Steady drift of the field.")
    ppm_walk: float = Field(
        0.0, description="Standard deviation of the field's random walk after an hour."
    )
    gain_per_hour: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0), description="Steady relative drift of the x, y and z gradients."
    )
    gain_walk: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0), description="Standard deviations of their random walks after an hour."
    )
    minutes_apart: float = Field(
        gt=0, description="From the start of one scan to that of the next."
    )
    start_minutes: float = Field(
        0.0, ge=0, description="The start of the first scan, after the scanner was set up."
    )

    @property
    def field(self) -> bool:
        return bool(self.ppm_per_hour or self.ppm_walk)

    @property
    def gain(self) -> bool:
        return any((*self.gain_per_hour, *self.gain_walk))


def drift_options(row: SessionDriftSchema) -> dict[str, Any]:
    """The keywords of the library's ``SessionDrift`` that ``row`` sets."""
    return row.model_dump(exclude={"minutes_apart", "start_minutes"})


def check_session_drift(config: Any) -> None:
    for name, scanner in config.scanners.items():
        if (row := scanner.session_drift) is None:
            continue
        key = f"scanner_twin.scanners.{name}.session_drift"
        if not (row.field or row.gain):
            raise ValueError(f"{key} changes nothing: give it a drift or a walk")
        ask(key, "scanner_session", ("SessionDrift",),
            lambda m, row=row: m.SessionDrift(**drift_options(row), seed=0))  # fmt: skip
