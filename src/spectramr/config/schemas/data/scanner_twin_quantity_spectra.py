"""``data.scanner_twin.quantity.scan`` ``kind: spectra``: spectra of one voxel or of a whole slice, of
protons, phosphorus-31 or deuterium. SIMULATED; lines and amounts are those of ``spectramr_io``."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_paradigm import Size

__all__ = [
    "DeuteriumSchema",
    "MegaPressSchema",
    "PhosphorusSchema",
    "PressSchema",
    "SpectraScanSchema",
    "SpectrumVoxelSchema",
]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)


class PressSchema(BaseModel):
    """PRESS of protons, its protocol a ``spin_echo`` whose ``te_ms`` is that of both echoes."""

    model_config = _FROZEN

    kind: Literal["press"]
    te1_ms: float = Field(15.0, gt=0, description="First part of the echo time.")
    water_residual: float = Field(0.0, ge=0, le=1, description="Share of the water that is left.")
    macromolecules: bool = Field(False, description="The broad lines under those of the brain.")


class MegaPressSchema(PressSchema):
    """Two scans of one voxel, whose difference shows GABA."""

    kind: Literal["mega_press"]  # type: ignore[assignment]
    edit_ppm: float = Field(1.9, description="Place of the editing pulses.")
    other_ppm: float = Field(7.5, description="Their place in the other scan.")
    edit_width_hz: float = Field(60.0, gt=0, description="Their width at half their turn.")


class PhosphorusSchema(BaseModel):
    """One pulse and a decay of phosphorus-31, at 7 T; the protocol is a ``gradient_echo`` whose
    ``te_ms`` is the delay to the first sample."""

    model_config = _FROZEN

    kind: Literal["phosphorus"]


class DeuteriumSchema(BaseModel):
    """The same of deuterium after labelled glucose, at 7 T."""

    model_config = _FROZEN

    kind: Literal["deuterium"]
    minutes: Size = Field(60.0, description="Since the glucose was given.")


class SpectrumVoxelSchema(BaseModel):
    """One box, as thick as the slice, about a drawn place of the tissue."""

    model_config = _FROZEN

    tissues: tuple[str, ...] = Field(min_length=1, description="Labels its centre lies in.")
    size_mm: tuple[Annotated[float, Field(gt=0)], Annotated[float, Field(gt=0)]] = Field(
        (20.0, 20.0), description="Along y and x."
    )


class SpectraScanSchema(BaseModel):
    """The spectra and the amounts that are their truth."""

    model_config = _FROZEN

    kind: Literal["spectra"]
    readout: Annotated[
        PressSchema | MegaPressSchema | PhosphorusSchema | DeuteriumSchema,
        Field(discriminator="kind"),
    ]
    voxel: SpectrumVoxelSchema | None = Field(
        None,
        description="One voxel; unset: phase-encoded spectra of the slice at scanner_twin.matrix.",
    )
    metabolites: tuple[str, ...] = Field(
        min_length=1,
        description="Lines whose mM are the channels of the target, by the library's names.",
    )
    samples: int = Field(512, ge=16, description="Samples of a decay, protocols.*.dwell_us apart.")
    ppm: tuple[float, float] | None = Field(
        None, description="Part of the spectrum that is served, low and high; unset: all of it."
    )
    linewidth_hz: Size = Field(0.0, description="Width of every line beyond the field of the maps.")
    concentrations: dict[str, dict[str, Size]] = Field(
        default_factory=dict, description="mM by tissue and metabolite, in place of the library's."
    )

    @property
    def images(self) -> int:
        """The scans of one item."""
        return 2 if self.readout.kind == "mega_press" else 1
