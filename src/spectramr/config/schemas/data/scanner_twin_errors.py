"""``data.scanner_twin.scanners.*.errors``: what a scanner does that its reconstruction does not know."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from spectramr.config.schemas.data.scanner_twin_anatomy import Anatomy
from spectramr.config.schemas.data.scanner_twin_line_terms import LineTermsSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = [
    "Harmonic",
    "ScannerTwinErrorDrawSchema",
    "ScannerTwinErrorScalesSchema",
    "ScannerTwinErrorsSchema",
    "ScannerTwinMotionSchema",
    "ScannerTwinNonlinearitySchema",
]

#: The names of ``spectramr_io.scanner_fields.HARMONICS``.
Harmonic = Literal[
    "1", "x", "y", "z", "xy", "xz", "yz", "x2-y2", "z2", "z3", "xz2", "yz2", "x3-3xy2", "3x2y-y3",
]  # fmt: skip
_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)


class ScannerTwinMotionSchema(BaseModel):
    """Rigid motion between excitations, drawn anew for every scan; in the plane unless
    ``through_plane``."""

    model_config = _FROZEN

    kind: Literal["jitter", "drift", "step"] = Field(
        description="jitter: a pose per excitation; drift: linear over the scan; step: one move at "
        "a random time."
    )
    translation_mm: float = Field(
        0.0, ge=0, description="Standard deviation of the displacement along x and y."
    )
    rotation_deg: float = Field(
        0.0, ge=0, description="Standard deviation of the rotation about z."
    )
    through_plane: bool = Field(
        False,
        description="item: volume: move along z and turn about x and y too, by the same sizes.",
    )
    reference_pose: Literal["mean", "kspace_centre"] = Field(
        "mean",
        description="The pose of the target. mean: of the scan (jitter: of its distribution). "
        "kspace_centre: of the excitation that reads the central line.", json_schema_extra=LATE)


class ScannerTwinNonlinearitySchema(BaseModel):
    """Field of each gradient coil besides its linear term, as spherical harmonics."""

    model_config = _FROZEN

    x: dict[Harmonic, float] = Field(
        default_factory=dict, description="Displacement in mm at radius_mm, x coil."
    )
    y: dict[Harmonic, float] = Field(
        default_factory=dict, description="Displacement in mm at radius_mm, y coil."
    )
    z: dict[Harmonic, float] = Field(
        default_factory=dict, description="Displacement in mm at radius_mm, z coil."
    )
    radius_mm: float = Field(100.0, gt=0, description="Radius of the coefficients.")

    @model_validator(mode="after")
    def some_coefficient(self) -> ScannerTwinNonlinearitySchema:
        if not any(v for axis in (self.x, self.y, self.z) for v in axis.values()):
            raise ValueError(
                "scanner_twin.scanners.*.errors.gradient_nonlinearity needs a nonzero coefficient"
            )
        return self


class ScannerTwinErrorScalesSchema(BaseModel):
    """Ranges of the factors drawn per item on the sizes of ``errors``, one anatomy's."""

    model_config = _FROZEN

    delay: tuple[float, float] = Field((1.0, 1.0), description="Factor on gradient_delay_us.")
    eddy: tuple[float, float] = Field((1.0, 1.0), description="Factor on the eddy amplitudes, line_terms included.")
    motion: tuple[float, float] = Field((1.0, 1.0), description="Factor on the movement sizes.")

    @field_validator("delay", "eddy", "motion")
    @classmethod
    def ordered(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 0 <= value[0] <= value[1]:
            raise ValueError(f"scanner_twin.scanners.*.errors.draw needs 0 <= low <= high: {value}")
        return value


class ScannerTwinErrorDrawSchema(BaseModel):
    """Sizes of the errors drawn for each item from its seed."""

    model_config = _FROZEN

    clean_share: float = Field(
        0.0, ge=0, lt=1, description="Share of items scanned without errors."
    )
    clean_each: bool = Field(
        False,
        description="Draw clean_share for the delay, the eddy currents and the movement one by one, so "
        "that items have some of them and not others. False: all or none.",
    )
    scales: dict[Anatomy, ScannerTwinErrorScalesSchema] = Field(
        description="Factor ranges per anatomy."
    )


class ScannerTwinErrorsSchema(BaseModel):
    """What the reconstruction does not know: in the input scan, never in the target, except the
    slice profile, which is part of both."""

    model_config = _FROZEN

    gradient_delay_us: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0), description="Delay of the x, y and z gradients."
    )
    gradient_scale_error: tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0),
        description="Relative error of the strength of the x, y and z gradients: 0.01 makes "
        "the image 1 % longer along the axis. The scanner's own, so clean items have it too.",
        json_schema_extra=LATE,
    )
    eddy: list[tuple[float, float]] = Field(
        default_factory=list, description="Eddy currents as (amplitude, time constant in ms)."
    )
    motion: ScannerTwinMotionSchema | None = Field(None, description="Motion during the scan.")
    slice_profile: str = Field(
        "uniform", description="Slice profile, one of spectramr_io.scanner_errors.SLICE_PROFILES."
    )

    gradient_nonlinearity: ScannerTwinNonlinearitySchema | None = Field(
        None, description="Nonlinear gradient coils; the scanner's own, so never drawn."
    )
    line_terms: LineTermsSchema | None = Field(
        None,
        description="item: volume: eddy currents across the axes and of the static field. That and "
        "spin echoes of a slice: the drift of that field.",
        json_schema_extra=LATE,
    )
    draw: ScannerTwinErrorDrawSchema | None = Field(
        None, description="Sizes drawn per item; unset: the sizes above for every item."
    )

    @model_validator(mode="after")
    def profile_stays(self) -> ScannerTwinErrorsSchema:
        if self.motion and self.motion.through_plane and self.slice_profile != "uniform":
            raise ValueError(
                "scanner_twin.scanners.*.errors.motion.through_plane is not modelled with a "
                "slice_profile"
            )
        return self

    @model_validator(mode="after")
    def validate_draw(self) -> ScannerTwinErrorsSchema:
        if self.draw is None:
            return self
        configured = {
            "delay": any(self.gradient_delay_us),
            "eddy": bool(self.eddy) or bool(self.line_terms and self.line_terms.eddy),
            "motion": self.motion is not None,
        }
        if not any(configured.values()):
            raise ValueError("scanner_twin.scanners.*.errors.draw: no error has a size to draw")
        for anatomy, scales in self.draw.scales.items():
            unread = [
                k for k, has in configured.items() if not has and getattr(scales, k) != (1, 1)
            ]
            if unread:
                raise ValueError(
                    f"scanner_twin.scanners.*.errors.draw.scales.{anatomy} scales {unread}, "
                    "which errors does not set"
                )
        return self

    @property
    def needs_engine(self) -> bool:
        """Whether the closed form of a slice has no scan with these errors."""
        return (
            any(self.gradient_delay_us)
            or bool(self.eddy)
            or bool(self.line_terms and self.line_terms.eddy)
            or self.motion is not None
            or self.gradient_nonlinearity is not None
        )

    @property
    def input_only(self) -> bool:
        """Whether the input scan differs from the target by more than noise and converter."""
        return (
            self.needs_engine or self.line_terms is not None or any(self.gradient_scale_error)
        )

    @field_validator("eddy")
    @classmethod
    def positive_time(cls, value: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if any(tau <= 0 for _, tau in value):
            raise ValueError(f"scanner_twin.scanners.*.errors.eddy needs positive times: {value}")
        return value
