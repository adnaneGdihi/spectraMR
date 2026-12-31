"""``data.scanner_twin.functional``: a schedule of events given to the second, and the shape of the
haemodynamic response. Unset values are ASSUMPTIONS of ``spectramr_io.functional_paradigm``."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.renames import reject_renamed_keys

__all__ = ["ScannerTwinConditionSchema", "ScannerTwinHrfSchema", "ScannerTwinScheduleSchema"]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
_Time = Annotated[float, Field(ge=0, allow_inf_nan=False)]
_Spread = Annotated[float | None, Field(ge=0, lt=0.5, json_schema_extra=LATE)]
_Weight = Annotated[float, Field(allow_inf_nan=False)]


class ScannerTwinConditionSchema(BaseModel):
    """The events of one condition."""

    model_config = _FROZEN

    onsets_s: list[_Time] = Field(min_length=1, description="Start of each event in the run, s.")
    durations_s: _Time | list[_Time] = Field(description="Length of every event, or of each, s.")
    weights: _Weight | list[_Weight] = Field(
        1.0, description="Activity of every event, or of each, over the regions' amplitude."
    )

    @model_validator(mode="after")
    def one_each(self) -> ScannerTwinConditionSchema:
        for name in ("durations_s", "weights"):
            value = getattr(self, name)
            if isinstance(value, list) and len(value) != len(self.onsets_s):
                raise ValueError(
                    f"scanner_twin.functional.paradigm.{name}: {len(value)} values for "
                    f"{len(self.onsets_s)} onsets_s"
                )
        return self

    def durations(self) -> tuple[float, ...]:
        d = self.durations_s
        return tuple(d) if isinstance(d, list) else (d,) * len(self.onsets_s)


class ScannerTwinScheduleSchema(BaseModel):
    """The same events in every run; region q follows condition q modulo their number."""

    model_config = _FROZEN

    takes_regions: ClassVar[bool] = True
    kind: Literal["schedule"]
    conditions: list[ScannerTwinConditionSchema] = Field(
        min_length=1, max_length=8, description="The events of each condition."
    )

    @property
    def condition_count(self) -> int:
        return len(self.conditions)

    def least_s(self) -> float:
        return max(
            onset + length
            for row in self.conditions
            for onset, length in zip(row.onsets_s, row.durations(), strict=True)
        )


class ScannerTwinHrfSchema(BaseModel):
    """A double gamma: a response minus a share of a later undershoot."""

    model_config = _FROZEN

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("data.scanner_twin.functional.hrf"))  # type: ignore[arg-type]
    )

    response_delay_s: float | None = Field(
        None, gt=0, description="Mean of the response; unset: 6."
    )
    undershoot_delay_s: float | None = Field(
        None, gt=0, description="Of the undershoot; unset: 16."
    )
    response_dispersion_s: float | None = Field(None, gt=0, description="Unset: 1.")
    undershoot_dispersion_s: float | None = Field(None, gt=0, description="Unset: 1.")
    undershoot_fraction: float | None = Field(
        None, ge=0, lt=1, description="Undershoot over response; unset: 1/6."
    )
    spread: float | None = Field(
        None,
        ge=0,
        lt=0.5,
        description="Relative spread of both delays between regions; unset: 0.1.",
    )
    length_s: float | None = Field(None, gt=0, description="Where the response is cut; unset: 32.")
    onset_s: float | None = Field(
        None,
        ge=0,
        lt=32,
        description="Rest between activity and response; unset: 0.",
        json_schema_extra=LATE,
    )
    patient_spread: _Spread = Field(None, description="Of both delays between patients; unset: 0.")
    dispersion_spread: _Spread = Field(None, description="Of the widths between regions; unset: 0.")
    undershoot_spread: _Spread = Field(None, description="Of undershoot_fraction; unset: 0.")

    @model_validator(mode="after")
    def outlasts_the_response(self) -> ScannerTwinHrfSchema:
        if self.length_s is not None and self.length_s <= (self.response_delay_s or 6.0):
            raise ValueError(
                f"scanner_twin.functional.hrf.length_s {self.length_s:g} cuts the response off before "
                "its mean, response_delay_s"
            )
        return self
