"""What the brain does in a BOLD run of the scanner twin, and the sizes that may be ranges."""

from __future__ import annotations

import math
from typing import Annotated, Any, ClassVar, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.core.ranges import bounds

__all__ = [
    "Positive",
    "ScannerTwinBlocksSchema",
    "ScannerTwinEventsSchema",
    "ScannerTwinRestSchema",
    "Size",
    "bounds",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_LATE: dict[str, Any] = {"json_schema_extra": LATE}


def _size(value: Any) -> Any:
    low, high = bounds(value)
    if not (math.isfinite(high) and 0 <= low <= high):
        raise ValueError(f"needs 0 <= low <= high, got {value}")
    return value


def _positive(value: Any) -> Any:
    if not bounds(_size(value))[0] > 0:
        raise ValueError(f"must be positive, got {value}")
    return value


#: A number, or a range one value is drawn from per run.
Size = Annotated[float | tuple[float, float], AfterValidator(_size)]
Positive = Annotated[float | tuple[float, float], AfterValidator(_positive)]


class ScannerTwinBlocksSchema(BaseModel):
    """One condition, on and off in turn for the whole run."""

    model_config = _FROZEN

    takes_regions: ClassVar[bool] = True
    kind: Literal["blocks"] = "blocks"
    on_s: Positive = Field(20.0, description="Length of a block of activity, s.")
    off_s: Positive = Field(20.0, description="Rest before each block, s.")
    start_s: float | None = Field(
        None, ge=0, description="Start of the first block; unset: after off_s.", **_LATE
    )  # fmt: skip

    @property
    def condition_count(self) -> int:
        return 1

    def least_s(self) -> float:
        """The shortest run that holds it."""
        start = bounds(self.off_s)[1] if self.start_s is None else self.start_s
        return start + bounds(self.on_s)[1]


class ScannerTwinEventsSchema(BaseModel):
    """Short events, each of a condition drawn at random; every condition has at least one."""

    model_config = _FROZEN

    takes_regions: ClassVar[bool] = True
    kind: Literal["events"] = "events"
    conditions: int = Field(
        1, ge=1, le=8, description="Conditions; region q follows q modulo them."
    )
    duration_s: Positive = Field(1.0, description="Length of an event, s.")
    gap_s: tuple[float, float] = Field(
        (4.0, 12.0), description="Range of the rest before each event, drawn per event, s."
    )

    @model_validator(mode="after")
    def ordered(self) -> ScannerTwinEventsSchema:
        _positive(self.gap_s)
        return self

    @property
    def condition_count(self) -> int:
        return self.conditions

    def least_s(self) -> float:
        return self.conditions * (self.gap_s[1] + bounds(self.duration_s)[1])


class ScannerTwinRestSchema(BaseModel):
    """Slow fluctuations shared by the regions of a network, and no task."""

    model_config = _FROZEN

    takes_regions: ClassVar[bool] = False
    kind: Literal["rest"] = "rest"
    networks: int = Field(2, ge=1, le=8, description="Independent fluctuations.")
    regions_per_network: int = Field(2, ge=1, le=8, description="Regions that share one.")
    correlation: float = Field(0.7, ge=0, le=1, description="Of the regions of a network.")
    band_hz: tuple[float, float] = Field((0.01, 0.1), description="Band of the fluctuations.")
    between: float = Field(
        0.0, ge=-1, le=1, description="Correlation of two networks; below 0: opposed.", **_LATE
    )  # fmt: skip

    @model_validator(mode="after")
    def ordered(self) -> ScannerTwinRestSchema:
        low, high = self.band_hz
        if not 0 < low < high:
            raise ValueError(
                f"scanner_twin.functional.paradigm.band_hz: 0 < low < high: {low, high}"
            )
        least = -1 / (self.networks - 1) if self.networks > 1 else 0.0
        if self.between < least or (self.networks == 1 and self.between):
            raise ValueError(
                f"scanner_twin.functional.paradigm.between: {self.networks} networks correlate by "
                f"{least:.3g} at least, got {self.between}"
            )
        return self

    def check_networks(self, where: str, names: tuple[str, ...]) -> None:
        """Refuse what the named networks of ``functional`` leave unread or contradict."""
        if self.networks != len(names):
            raise ValueError(
                f"{where}.paradigm.networks: {self.networks}, but networks names {len(names)}"
            )
        if self.regions_per_network != type(self).model_fields["regions_per_network"].default:
            raise ValueError(f"{where}.paradigm.regions_per_network is not read with networks")

    def least_s(self) -> float:
        return 0.0
