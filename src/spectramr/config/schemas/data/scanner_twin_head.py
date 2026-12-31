"""``data.scanner_twin.head``: T1-weighted volumes of people as the heads the twin scans. The outlines are
measured; the split into five tissues, their values and every scan are SIMULATED."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_labelled import (
    LabelValuesSchema,
    check_subject_sets,
)

__all__ = ["HEAD_CLASS", "HEAD_TISSUES", "HeadPatientsSchema", "check_head"]

HEAD_CLASS = "brain/head"
#: The tissues a volume is split into, as ``spectramr_io.measured_head`` names them.
HEAD_TISSUES = ("white_matter", "cortical_grey", "csf", "fat", "muscle")
_KEY = "scanner_twin.head"
#: What acts on a drawn body, on one label a voxel, or on air, which the volume does not tell from bone.
_UNREAD = (
    "physiology", "blood_flow", "susceptibility", "susceptibility_dephasing", "target_scan", "patient_options",
    "tissue_cv", "inserted_lesions", "magnetic_tissue", "implants", "spin_physics", "generators",
)  # fmt: skip


class HeadPatientsSchema(BaseModel):
    """T1-weighted gradient echoes with the scalp on, one NIfTI per subject."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern: str = Field(description="Path of the volume of {subject}; its affine gives the axes.")
    train: list[str] = Field(min_length=1, description="Subjects of the training set.")
    probe: list[str] = Field(min_length=1, description="Subjects the controller is scored on.")
    heldout: list[str] = Field(min_length=1, description="Subjects scored once after training.")
    below_top_mm: tuple[float, float] = Field(
        (30.0, 60.0), description="Depths a slice is drawn from, down from the top of the brain."
    )
    slice_mm: float = Field(
        5.0, gt=0, description="Slice thickness; the volume is averaged over it."
    )
    grey: float = Field(
        0.76, gt=0, lt=1, description="Brightness of grey matter in the volumes, white matter at 1."
    )
    fluid: float = Field(
        0.40, gt=0, lt=1, description="That of fluid. Both defaults: eleven people at 3 T, TR 9.9 ms, 8 degrees."
    )  # fmt: skip
    values: dict[str, LabelValuesSchema] = Field(
        default_factory=dict,
        description="Per tissue (white_matter, cortical_grey, csf, fat, muscle), values in place of the library's.",
    )

    @model_validator(mode="after")
    def whose(self) -> HeadPatientsSchema:
        check_subject_sets(_KEY, self)
        if not 0 <= self.below_top_mm[0] <= self.below_top_mm[1]:
            raise ValueError(f"{_KEY}.below_top_mm must be 0 <= low <= high: {self.below_top_mm}")
        if not self.fluid < self.grey:
            raise ValueError(f"{_KEY}: fluid {self.fluid} must be darker than grey {self.grey}")
        if unknown := sorted(set(self.values) - set(HEAD_TISSUES)):
            raise ValueError(f"{_KEY}.values: {unknown} is not one of {HEAD_TISSUES}")
        return self


def check_head(config: Any) -> None:
    """The class and its block go together, without what a split volume cannot give."""
    named = [p for p in config.patients if p.split("/")[1:2] == ["head"]]
    if named != ([HEAD_CLASS] if config.head is not None else []):
        raise ValueError(f"{_KEY} is read by the class {HEAD_CLASS}, and needed by it: got {named}")
    if config.head is None:
        return
    if found := [name for name in _UNREAD if getattr(config, name)]:
        raise ValueError(f"{_KEY} is not simulated with {found}")
