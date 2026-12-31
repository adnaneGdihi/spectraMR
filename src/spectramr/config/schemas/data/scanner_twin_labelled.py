"""``data.scanner_twin.labelled``: tissue label volumes of the user's own as patients. The shapes are the
user's, and so are the licence and the consent they need; the values and every scan are SIMULATED."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "GIVEN",
    "LABELLED_ANATOMIES",
    "LabelValuesSchema",
    "LabelledPatientsSchema",
    "check_labelled",
    "check_subject_sets",
]

#: The pathologies whose patients are read from files; each has a block of its name.
GIVEN = ("measured", "scan", "labelled", "head")
_FROZEN = ConfigDict(extra="forbid", frozen=True)
_KEY = "scanner_twin.labelled"
#: The anatomies ``<anatomy>/labelled`` can name: those whose lesion is not judged against a healthy twin.
LABELLED_ANATOMIES = ("brain", "knee")
#: Settings that act on the body the library draws, which a volume of labels does not have.
_DRAWN_ONLY = (
    "physiology", "blood_flow", "susceptibility_dephasing", "target_scan", "patient_options",
    "tissue_cv", "knee_adc",
)  # fmt: skip


class LabelValuesSchema(BaseModel):
    """Values of one tissue in place of the library's; a tissue it has none for, such as a stroke,
    needs all four."""

    model_config = _FROZEN

    t1_ms: float | None = Field(None, gt=0)
    t2_ms: float | None = Field(None, gt=0)
    pd: float | None = Field(None, ge=0, description="Proton density relative to CSF.")
    adc_mm2_s: float | None = Field(None, ge=0)

    def given(self) -> dict[str, float]:
        """By the names the library takes."""
        row = {"t1": self.t1_ms, "t2": self.t2_ms, "pd": self.pd, "adc": self.adc_mm2_s}
        return {name: value for name, value in row.items() if value is not None}


def check_subject_sets(key: str, row: Any) -> None:
    """``row.pattern`` names a file per subject, and each subject is in one set."""
    if "{subject}" not in row.pattern:
        raise ValueError(f"{key}.pattern lacks {{subject}}")
    named = [*row.train, *row.probe, *row.heldout]
    if repeated := sorted({v for v in named if named.count(v) > 1}):
        raise ValueError(f"{key}: {repeated} is in more than one patient set, or twice in one")


class LabelledPatientsSchema(BaseModel):
    """NIfTI volumes of whole numbers, one per subject, that stand still."""

    model_config = _FROZEN

    pattern: str = Field(
        description="Path of the volume of {subject}; its affine gives axes and size."
    )
    names: dict[int, str] = Field(
        min_length=1, description="Tissue of every number in the volumes, by its name in the twin."
    )
    values: dict[str, LabelValuesSchema] = Field(
        default_factory=dict, description="Per tissue, values in place of the library's."
    )
    train: list[str] = Field(min_length=1, description="Subjects of the training set.")
    probe: list[str] = Field(min_length=1, description="Subjects the controller is scored on.")
    heldout: list[str] = Field(min_length=1, description="Subjects scored once after training.")
    slice_z_mm: tuple[float, float] = Field(
        (0.0, 0.0),
        description="Heights a slice is drawn from, up from the middle of the brain (or of the volume).",
    )
    slice_mm: float = Field(
        gt=0, description="Slice thickness: that of the volumes, which are not resampled."
    )

    @model_validator(mode="after")
    def whose(self) -> LabelledPatientsSchema:
        check_subject_sets(_KEY, self)
        if self.slice_z_mm[0] > self.slice_z_mm[1]:
            raise ValueError(f"{_KEY}.slice_z_mm must be low <= high: {self.slice_z_mm}")
        if unread := sorted(set(self.values) - set(self.names.values())):
            raise ValueError(f"{_KEY}.values: names has no {unread}")
        return self


def check_labelled(config: Any) -> None:
    """The class and its block go together, and nothing acts on a body that only the library draws."""
    named = [p for p in config.patients if p.split("/")[1:2] == ["labelled"]]
    row = config.labelled
    if len(named) != (row is not None):
        raise ValueError(f"{_KEY} is read by one class <anatomy>/labelled: got {named}")
    if row is None:
        return
    if named[0].split("/") not in [[a, "labelled"] for a in LABELLED_ANATOMIES]:
        raise ValueError(
            f"scanner_twin.patients: {named[0]!r} is not one of {LABELLED_ANATOMIES}/labelled"
        )
    if found := [name for name in _DRAWN_ONLY if getattr(config, name)]:
        raise ValueError(
            f"{_KEY}: no body is drawn for {found}: a volume of labels stands as it is"
        )
    if (iron := config.magnetic_tissue) is not None and iron.iron:
        raise ValueError(f"{_KEY}: magnetic_tissue.iron needs the nuclei of a simulated brain")
    if config.patient_field == "tissue":
        raise ValueError(
            f"{_KEY}: patient_field: tissue is not parted from the shim for label volumes"
        )
    if any(s.draw is not None and s.draw.field_t is not None for s in config.scanners.values()):
        raise ValueError(
            f"{_KEY}: scanners.*.draw.field_t would read the volume anew for every item"
        )
    if config.volume is not None and config.volume.slice_mm != row.slice_mm:
        raise ValueError(
            f"scanner_twin.volume.slice_mm {config.volume.slice_mm:g} differs from {_KEY}.slice_mm "
            f"{row.slice_mm:g}, that of the label volumes"
        )
