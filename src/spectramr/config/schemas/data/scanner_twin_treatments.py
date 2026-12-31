"""``data.scanner_twin.course``: the treatments of a simulated tumour and their doses. The values
left unset are those of ``spectramr_io.patient_treatments``, some of them ASSUMPTIONS."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = [
    "TREATMENTS",
    "ChemotherapyValuesSchema",
    "RadiotherapyValuesSchema",
    "SurgeryValuesSchema",
    "Treatment",
    "TreatmentValuesSchema",
    "check_treatments",
    "library_treatment",
]

_FROZEN = ConfigDict(extra="forbid", frozen=True)
#: The batch key ``treatment`` is the index into this tuple: append, never reorder.
Treatment = Literal["none", "radiotherapy", "chemotherapy", "surgery", "chemoradiotherapy"]
TREATMENTS: tuple[Treatment, ...] = (
    "none", "radiotherapy", "chemotherapy", "surgery", "chemoradiotherapy",
)  # fmt: skip
#: Each treatment to the library's rows it is made of.
_PARTS: dict[str, tuple[str, ...]] = {
    "none": (),
    "chemoradiotherapy": ("radiotherapy", "chemotherapy"),
}


class RadiotherapyValuesSchema(BaseModel):
    """Fractions that each leave ``exp(-alpha d - beta d^2)`` of the cells."""

    model_config = _FROZEN

    fractions: int | None = Field(None, ge=1, description="Number of fractions; unset: 30.")
    dose_gy: float | None = Field(None, gt=0, description="Dose of a fraction; unset: 2.")
    per_week: int | None = Field(None, ge=1, le=7, description="Fractions a week; unset: 5.")
    alpha_per_gy: float | None = Field(
        None, gt=0, description="Radiosensitivity; unset: 0.03, an assumption."
    )
    alpha_beta_gy: float | None = Field(None, gt=0, description="alpha / beta; unset: 10.")
    clearance_days: float | None = Field(
        None, ge=0, json_schema_extra=LATE,
        description="Time constant with which dead tissue leaves, 0 at once; unset: 60, an assumption.",
    )  # fmt: skip


class ChemotherapyValuesSchema(BaseModel):
    """Cycles of days on which the drug kills a share of the cells."""

    model_config = _FROZEN

    kill_per_day: float | None = Field(
        None,
        gt=0,
        description="Rate of cell death on a day of the drug; unset: 0.02, an assumption.",
    )
    cycles: int | None = Field(None, ge=1, description="Number of cycles; unset: 6.")
    on_days: float | None = Field(None, gt=0, description="Days on the drug per cycle; unset: 5.")
    cycle_days: float | None = Field(None, gt=0, description="Length of a cycle; unset: 28.")


class SurgeryValuesSchema(BaseModel):
    """The tissue within the enhancing edge becomes a fluid cavity."""

    model_config = _FROZEN

    margin_mm: float | None = Field(
        None, ge=0, description="Tissue removed beyond the enhancing edge; unset: 0."
    )


class TreatmentValuesSchema(BaseModel):
    """The values of each treatment; ``chemoradiotherapy`` takes those of its two parts."""

    model_config = _FROZEN

    radiotherapy: RadiotherapyValuesSchema | None = Field(None, description="Schedule and dose.")
    chemotherapy: ChemotherapyValuesSchema | None = Field(None, description="Schedule and kill.")
    surgery: SurgeryValuesSchema | None = Field(None, description="Extent.")


def library_treatment(name: str, start_day: float, values: TreatmentValuesSchema | None) -> Any:
    """``name`` begun on ``start_day``, as ``patient_course.course`` takes it; None for ``none``."""
    from spectramr.core.native_extension import extension_submodule

    parts = _PARTS.get(name, (name,))
    if not parts:
        return None
    user = "data.scanner_twin.item: course needs a spectramr_io with patient_treatments"
    library = extension_submodule(user, "patient_treatments", ("TREATMENTS",))
    out = []
    for part in parts:
        row = getattr(values, part, None)
        given = {} if row is None else row.model_dump(exclude_none=True)
        start = {"day" if part == "surgery" else "start_day": start_day}
        out.append(library.TREATMENTS[part](**start, **given))
    return out[0] if len(out) == 1 else tuple(out)


def check_treatments(row: Any) -> None:
    """Values belong to a treatment that is drawn and that the library accepts, and it begins before
    the earliest later scan. ``row`` is ``scanner_twin.course``."""
    where = "scanner_twin.course"
    if row.treatment_start_days != 1.0 and row.treatment_start_days >= row.interval_days[0]:
        raise ValueError(
            f"{where}.treatment_start_days {row.treatment_start_days:g} is not before the later scan, "
            f"at {row.interval_days[0]:g} days at the earliest"
        )
    if row.treatment_values is None:
        return
    drawn = {part for name in row.treatments for part in _PARTS.get(name, (name,))}
    given = [k for k in type(row.treatment_values).model_fields if getattr(row.treatment_values, k)]
    if unread := sorted(set(given) - drawn):
        raise ValueError(f"{where}.treatment_values {unread} are of no treatment in treatments")
    for name in given:
        try:
            library_treatment(name, row.treatment_start_days, row.treatment_values)
        except ValueError as exc:
            raise ValueError(f"{where}.treatment_values.{name}: {exc}") from exc
