"""``data.mixed.real_sessions``: measured multi-contrast sessions, one person and slice an item."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["SESSION_VALUES", "RealContrastSchema", "RealSessionsSchema"]

#: The acquisition values of a contrast: read from the file header, else declared; ``flip_deg``
#: is declared alone.
SESSION_VALUES = ("tr_ms", "te_ms", "ti_ms", "flip_deg", "field_t", "echo_train", "slice_mm")


class RealContrastSchema(BaseModel):
    """One contrast of a session. A value left unset must come from the file header."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contrast: str = Field(description="Its name in the manifest or session file.")
    protocol: str = Field(description="The data.scanner_twin protocol it corresponds to.")
    family: Literal["spin_echo", "inversion_recovery"] = Field(
        "spin_echo", description="Signal formula of the replay and synthesis terms."
    )
    tr_ms: float | None = Field(None, gt=0)
    te_ms: float | None = Field(None, gt=0)
    ti_ms: float | None = Field(None, ge=0)
    flip_deg: float | None = Field(
        None,
        gt=0,
        le=180,
        description="Excitation angle. The header's angle is not read for it.",
    )
    field_t: float | None = Field(None, gt=0)
    echo_train: int | None = Field(None, ge=1)
    slice_mm: float | None = Field(None, gt=0)


class RealSessionsSchema(BaseModel):
    """The measured side of a mixed run of sessions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest: str = Field(description="v1 manifest of the training people's HDF5 files.")
    contrasts: list[RealContrastSchema] = Field(
        min_length=1, description="In the order of data.scanner_twin.protocol_of."
    )
    coil_maps_root: str = Field(description="Directory of <subject>_<contrast>.pt coil maps.")
    coil_maps_contrast: str = Field(description="The contrast whose maps the session uses.")
    coil_maps_recipe: Literal["all_reps_mean", "input_repetition"]
    coil_maps_acs_size: int | None = Field(None, ge=1)
    coil_maps_missing: Literal["raise", "estimate"] = "raise"
    acceleration: float = Field(gt=1.0, description="Of the served lines, which are columns.")
    center_fraction: float = Field(gt=0.0, lt=1.0)
    line_pattern: Literal["equispaced", "random"]
    registration: Literal["none", "translation"] = Field(
        description="Of the repetitions of one contrast; contrasts are not registered."
    )
    num_workers: int = Field(0, ge=0)
    validation_manifest: str | None = Field(
        None,
        description="v1 manifest of the people data.mixed.validate_real scores; none of them may "
        "be in manifest.",
    )
    test_sessions: list[str] = Field(
        default_factory=list,
        description="Session files the held-out pass reads instead of the simulated people.",
    )

    @model_validator(mode="after")
    def _names(self) -> RealSessionsSchema:
        names = [c.contrast for c in self.contrasts]
        if len(set(names)) != len(names):
            raise ValueError(f"data.mixed.real_sessions.contrasts repeats one: {names}")
        if self.coil_maps_recipe == "all_reps_mean":
            raise ValueError(
                "data.mixed.real_sessions.coil_maps_recipe 'all_reps_mean' puts the target's "
                "repetitions into the maps, and so into the input; declare 'input_repetition'"
            )
        if self.coil_maps_contrast not in names:
            raise ValueError(
                f"data.mixed.real_sessions.coil_maps_contrast {self.coil_maps_contrast!r} is not "
                f"one of {names}"
            )
        return self
